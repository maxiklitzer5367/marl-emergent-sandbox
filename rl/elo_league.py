"""Elo ranking system, self-play matchmaking & Hall-of-Fame snapshot league."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from core.config import EloConfig
from core.storage import SandboxDatabase


def elo_expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def elo_update(
    rating_a: float,
    rating_b: float,
    score_a: float,
    k_factor: float = 24.0,
    min_rating: float = 100.0,
) -> Tuple[float, float, float, float]:
    """Updates two Elo ratings and returns (new_a, new_b, delta_a, delta_b)."""
    exp_a = elo_expected_score(rating_a, rating_b)
    exp_b = 1.0 - exp_a
    delta_a = k_factor * (score_a - exp_a)
    delta_b = k_factor * ((1.0 - score_a) - exp_b)
    new_a = max(min_rating, rating_a + delta_a)
    new_b = max(min_rating, rating_b + delta_b)
    return new_a, new_b, new_a - rating_a, new_b - rating_b


@dataclass
class LeagueSnapshot:
    snapshot_id: str
    policy_group: str
    env_name: str
    generation: int
    episode: int
    step: int
    elo_rating: float
    weights_cpu: Dict[str, torch.Tensor]
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "policy_group": self.policy_group,
            "env_name": self.env_name,
            "generation": self.generation,
            "episode": self.episode,
            "step": self.step,
            "elo_rating": round(self.elo_rating, 1),
            "created_at": round(self.created_at, 2),
            "metadata": self.metadata,
        }


class EloLeagueManager:
    """Tracks live Elo ratings, match history and Hall-of-Fame snapshots across restarts."""

    def __init__(self, elo_cfg: EloConfig, db: Optional[SandboxDatabase] = None) -> None:
        self.cfg = elo_cfg.model_copy(deep=True)
        self.db = db
        self._lock = threading.RLock()
        self.ratings: Dict[str, float] = {}
        self.hall_of_fame: Dict[str, List[LeagueSnapshot]] = {}
        self.total_matches: int = 0

    def ensure_agent(
        self,
        agent_key: str,
        policy_group: str,
        env_name: str,
        display_name: str,
        morphology: Optional[Dict[str, Any]] = None,
        generation: int = 0,
        parent_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> float:
        with self._lock:
            if agent_key not in self.ratings:
                existing = self.db.get_agent(agent_key) if self.db else None
                if existing is not None:
                    self.ratings[agent_key] = float(existing["elo_rating"])
                else:
                    self.ratings[agent_key] = float(self.cfg.initial_rating)
            if self.db is not None:
                self.db.upsert_agent(
                    agent_key=agent_key,
                    policy_group=policy_group,
                    env_name=env_name,
                    display_name=display_name,
                    initial_elo=self.ratings[agent_key],
                    morphology=morphology,
                    generation=generation,
                    parent_key=parent_key,
                    metadata=metadata,
                )
            return self.ratings[agent_key]

    def get_rating(self, agent_key: str) -> float:
        with self._lock:
            return float(self.ratings.get(agent_key, self.cfg.initial_rating))

    def record_team_match(
        self,
        run_id: Optional[str],
        env_name: str,
        episode: int,
        step: int,
        team_a_keys: List[str],
        team_b_keys: List[str],
        winner: Optional[str],
        team_a_label: str,
        team_b_label: str,
        duration_steps: int,
        rewards_by_key: Dict[str, float],
        survival_by_key: Dict[str, int],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        if not team_a_keys or not team_b_keys:
            return {}
        with self._lock:
            if winner == team_a_label or winner == "a":
                score_a = 1.0
                out_a, out_b = "win", "loss"
            elif winner == team_b_label or winner == "b":
                score_a = 0.0
                out_a, out_b = "loss", "win"
            else:
                score_a = 0.5
                out_a, out_b = "draw", "draw"

            avg_a = float(np.mean([self.ratings.get(k, self.cfg.initial_rating) for k in team_a_keys]))
            avg_b = float(np.mean([self.ratings.get(k, self.cfg.initial_rating) for k in team_b_keys]))
            _, _, delta_a, delta_b = elo_update(
                avg_a, avg_b, score_a, k_factor=self.cfg.k_factor, min_rating=self.cfg.min_rating
            )

            deltas: Dict[str, float] = {}
            for key in team_a_keys:
                new_r = max(self.cfg.min_rating, self.ratings.get(key, self.cfg.initial_rating) + delta_a)
                self.ratings[key] = new_r
                deltas[key] = delta_a
                if self.db is not None:
                    self.db.update_agent_stats(
                        key,
                        new_r,
                        rewards_by_key.get(key, 0.0),
                        survival_by_key.get(key, duration_steps),
                        out_a,
                    )
                    self.db.record_elo_change(
                        key, run_id, step, episode, new_r, delta_a, ",".join(team_b_keys), score_a
                    )

            for key in team_b_keys:
                new_r = max(self.cfg.min_rating, self.ratings.get(key, self.cfg.initial_rating) + delta_b)
                self.ratings[key] = new_r
                deltas[key] = delta_b
                if self.db is not None:
                    self.db.update_agent_stats(
                        key,
                        new_r,
                        rewards_by_key.get(key, 0.0),
                        survival_by_key.get(key, duration_steps),
                        out_b,
                    )
                    self.db.record_elo_change(
                        key, run_id, step, episode, new_r, delta_b, ",".join(team_a_keys), 1.0 - score_a
                    )

            self.total_matches += 1
            if self.db is not None:
                self.db.record_match(
                    run_id=run_id,
                    env_name=env_name,
                    episode=episode,
                    team_a_keys=team_a_keys,
                    team_b_keys=team_b_keys,
                    winner=winner,
                    duration_steps=duration_steps,
                    score_a=score_a,
                    score_b=1.0 - score_a,
                    metadata=metadata,
                )
            return deltas

    def record_ffa_match(
        self,
        run_id: Optional[str],
        env_name: str,
        episode: int,
        step: int,
        agent_keys: List[str],
        scores_by_key: Dict[str, float],
        rewards_by_key: Dict[str, float],
        survival_by_key: Dict[str, int],
        duration_steps: int,
    ) -> Dict[str, float]:
        """Pairwise scaled Elo update for free-for-all arenas (Squid Game)."""
        n = len(agent_keys)
        if n < 2:
            if n == 1 and self.db is not None:
                k = agent_keys[0]
                self.db.update_agent_stats(
                    k,
                    self.get_rating(k),
                    rewards_by_key.get(k, 0.0),
                    survival_by_key.get(k, duration_steps),
                    "none",
                )
            return {}
        with self._lock:
            scaled_k = self.cfg.k_factor / float(n - 1)
            deltas = {k: 0.0 for k in agent_keys}
            for i in range(n):
                for j in range(i + 1, n):
                    ki, kj = agent_keys[i], agent_keys[j]
                    ri = self.ratings.get(ki, self.cfg.initial_rating)
                    rj = self.ratings.get(kj, self.cfg.initial_rating)
                    si, sj = scores_by_key.get(ki, 0.0), scores_by_key.get(kj, 0.0)
                    if si > sj + 1e-6:
                        res = 1.0
                    elif sj > si + 1e-6:
                        res = 0.0
                    else:
                        res = 0.5
                    _, _, di, dj = elo_update(ri, rj, res, k_factor=scaled_k, min_rating=self.cfg.min_rating)
                    deltas[ki] += di
                    deltas[kj] += dj

            best_key = max(agent_keys, key=lambda k: scores_by_key.get(k, -1e9))
            worst_key = min(agent_keys, key=lambda k: scores_by_key.get(k, 1e9))

            for k in agent_keys:
                new_r = max(self.cfg.min_rating, self.ratings.get(k, self.cfg.initial_rating) + deltas[k])
                self.ratings[k] = new_r
                outcome = "win" if k == best_key else ("loss" if k == worst_key else "draw")
                if self.db is not None:
                    self.db.update_agent_stats(
                        k,
                        new_r,
                        rewards_by_key.get(k, 0.0),
                        survival_by_key.get(k, duration_steps),
                        outcome,
                    )
                    self.db.record_elo_change(
                        k, run_id, step, episode, new_r, deltas[k], "ffa_pool", 1.0 if k == best_key else 0.0
                    )
            self.total_matches += 1
            if self.db is not None:
                self.db.record_match(
                    run_id=run_id,
                    env_name=env_name,
                    episode=episode,
                    team_a_keys=[best_key],
                    team_b_keys=[k for k in agent_keys if k != best_key],
                    winner=best_key,
                    duration_steps=duration_steps,
                    score_a=float(scores_by_key.get(best_key, 0.0)),
                    score_b=float(np.mean([scores_by_key.get(k, 0.0) for k in agent_keys if k != best_key])),
                )
            return deltas

    def add_snapshot(
        self,
        policy_group: str,
        env_name: str,
        generation: int,
        episode: int,
        step: int,
        elo_rating: float,
        weights_cpu: Dict[str, torch.Tensor],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LeagueSnapshot:
        with self._lock:
            snap = LeagueSnapshot(
                snapshot_id=f"{policy_group}_ep{episode}_{uuid.uuid4().hex[:6]}",
                policy_group=policy_group,
                env_name=env_name,
                generation=int(generation),
                episode=int(episode),
                step=int(step),
                elo_rating=float(elo_rating),
                weights_cpu={k: v.detach().cpu().clone() for k, v in weights_cpu.items()},
                metadata=dict(metadata or {}),
            )
            pool = self.hall_of_fame.setdefault(policy_group, [])
            pool.append(snap)
            self._prune_pool(pool)
            return snap

    def _prune_pool(self, pool: List[LeagueSnapshot]) -> None:
        max_sz = max(2, int(self.cfg.hall_of_fame_size))
        if len(pool) <= max_sz:
            return
        keep_top = max_sz // 2
        by_elo = sorted(pool, key=lambda s: s.elo_rating, reverse=True)
        chosen: Dict[str, LeagueSnapshot] = {}
        for s in by_elo[:keep_top]:
            chosen[s.snapshot_id] = s
        by_age = sorted(pool, key=lambda s: s.created_at, reverse=True)
        for s in by_age:
            if len(chosen) >= max_sz:
                break
            chosen[s.snapshot_id] = s
        pool[:] = sorted(chosen.values(), key=lambda s: s.elo_rating, reverse=True)

    def sample_opponent_mode(self, rng: np.random.Generator) -> str:
        probs = np.array(
            [
                self.cfg.self_play_latest_prob,
                self.cfg.self_play_hof_prob,
                self.cfg.self_play_random_prob,
            ],
            dtype=np.float64,
        )
        probs /= max(1e-8, probs.sum())
        idx = int(rng.choice(3, p=probs))
        return ("latest", "hof", "random")[idx]

    def sample_hof_snapshot(
        self,
        policy_group: str,
        rng: np.random.Generator,
    ) -> Optional[LeagueSnapshot]:
        with self._lock:
            pool = self.hall_of_fame.get(policy_group, [])
            if not pool:
                return None
            elos = np.array([s.elo_rating for s in pool], dtype=np.float64)
            logits = (elos - elos.max()) / 200.0
            weights = np.exp(logits)
            weights /= max(1e-8, weights.sum())
            idx = int(rng.choice(len(pool), p=weights))
            return pool[idx]

    def list_hof_summaries(self, policy_group: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if policy_group:
                return [s.to_summary() for s in self.hall_of_fame.get(policy_group, [])]
            out: List[Dict[str, Any]] = []
            for pool in self.hall_of_fame.values():
                out.extend(s.to_summary() for s in pool)
            return sorted(out, key=lambda x: x["elo_rating"], reverse=True)

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            hof_serialized: Dict[str, List[Dict[str, Any]]] = {}
            for grp, pool in self.hall_of_fame.items():
                hof_serialized[grp] = [
                    {
                        "snapshot_id": s.snapshot_id,
                        "policy_group": s.policy_group,
                        "env_name": s.env_name,
                        "generation": s.generation,
                        "episode": s.episode,
                        "step": s.step,
                        "elo_rating": s.elo_rating,
                        "created_at": s.created_at,
                        "metadata": s.metadata,
                        "weights_cpu": {k: v.cpu() for k, v in s.weights_cpu.items()},
                    }
                    for s in pool
                ]
            return {
                "ratings": dict(self.ratings),
                "total_matches": self.total_matches,
                "hall_of_fame": hof_serialized,
            }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self.ratings = {k: float(v) for k, v in state.get("ratings", {}).items()}
            self.total_matches = int(state.get("total_matches", 0))
            self.hall_of_fame = {}
            for grp, items in state.get("hall_of_fame", {}).items():
                pool: List[LeagueSnapshot] = []
                for it in items:
                    pool.append(
                        LeagueSnapshot(
                            snapshot_id=it["snapshot_id"],
                            policy_group=it["policy_group"],
                            env_name=it["env_name"],
                            generation=int(it["generation"]),
                            episode=int(it["episode"]),
                            step=int(it["step"]),
                            elo_rating=float(it["elo_rating"]),
                            created_at=float(it.get("created_at", time.time())),
                            metadata=dict(it.get("metadata", {})),
                            weights_cpu=it["weights_cpu"],
                        )
                    )
                self.hall_of_fame[grp] = pool