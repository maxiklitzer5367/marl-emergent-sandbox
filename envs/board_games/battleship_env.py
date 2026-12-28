"""Fast Partial-Observability Self-Play Battleship environment (belief planes)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.config import BoardGameConfig, deep_merge_dicts
from core.plugin_registry import MARLEnvironment, REGISTRY
from core.types import (
    ActionSpec,
    AgentDescriptor,
    AgentObservation,
    GameCategory,
    ObservationSpec,
    RenderFrame,
    SpaceType,
    StepResult,
)


class _PlayerFleet:
    """Internal board representation holding ships & incoming damage."""

    def __init__(self, board_size: int) -> None:
        self.size = board_size
        # ship_id grid: -1 = water, >=0 = ship index
        self.ship_grid = np.full((board_size, board_size), -1, dtype=np.int16)
        self.hit_grid = np.zeros((board_size, board_size), dtype=np.bool_)
        self.ships_cells: List[List[Tuple[int, int]]] = []
        self.ships_sunk: List[bool] = []

    def place_random_fleet(self, fleet_sizes: List[int], rng: np.random.Generator) -> None:
        self.ship_grid.fill(-1)
        self.hit_grid.fill(False)
        self.ships_cells = []
        self.ships_sunk = []

        for ship_id, length in enumerate(fleet_sizes):
            placed = False
            for _ in range(400):
                horiz = bool(rng.random() < 0.5)
                if horiz:
                    r = int(rng.integers(0, self.size))
                    c = int(rng.integers(0, max(1, self.size - length + 1)))
                    coords = [(r, c + k) for k in range(length)]
                else:
                    r = int(rng.integers(0, max(1, self.size - length + 1)))
                    c = int(rng.integers(0, self.size))
                    coords = [(r + k, c) for k in range(length)]
                if all(0 <= cr < self.size and 0 <= cc < self.size and self.ship_grid[cr, cc] == -1 for cr, cc in coords):
                    for cr, cc in coords:
                        self.ship_grid[cr, cc] = ship_id
                    self.ships_cells.append(coords)
                    self.ships_sunk.append(False)
                    placed = True
                    break
            if not placed:
                # Deterministic fallback scan so fleet placement never fails
                for r in range(self.size):
                    for c in range(self.size - length + 1):
                        coords = [(r, c + k) for k in range(length)]
                        if all(self.ship_grid[cr, cc] == -1 for cr, cc in coords):
                            for cr, cc in coords:
                                self.ship_grid[cr, cc] = ship_id
                            self.ships_cells.append(coords)
                            self.ships_sunk.append(False)
                            placed = True
                            break
                    if placed:
                        break

    def receive_shot(self, r: int, c: int) -> Tuple[str, List[Tuple[int, int]]]:
        """Processes an incoming shot; returns ('miss'|'hit'|'sink', sunk_coords)."""
        self.hit_grid[r, c] = True
        sid = int(self.ship_grid[r, c])
        if sid < 0:
            return "miss", []
        cells = self.ships_cells[sid]
        if all(self.hit_grid[cr, cc] for cr, cc in cells):
            self.ships_sunk[sid] = True
            return "sink", list(cells)
        return "hit", []

    def remaining_ships(self) -> int:
        return sum(1 for sunk in self.ships_sunk if not sunk)

    def remaining_cells(self) -> int:
        total = 0
        for cells, sunk in zip(self.ships_cells, self.ships_sunk):
            if not sunk:
                total += sum(1 for cr, cc in cells if not self.hit_grid[cr, cc])
        return total

    def all_sunk(self) -> bool:
        return len(self.ships_sunk) > 0 and all(self.ships_sunk)


@REGISTRY.register
class BattleshipEnv(MARLEnvironment):
    """Turn-based Partial-Observability Battleship (agents never see hidden enemy ships)."""

    ENV_NAME = "board_battleship"
    DISPLAY_NAME = "Self-Play Battleship Arena"
    CATEGORY = GameCategory.BOARD_GAME
    DESCRIPTION = (
        "Partial-observability naval duel. Each agent observes only its own fleet and "
        "its hit/miss/sunk belief planes with exact legal target masking."
    )
    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        env_id: int = 0,
    ) -> None:
        base_cfg = BoardGameConfig().model_dump()
        merged = deep_merge_dicts(base_cfg, config or {})
        merged["env_name"] = self.ENV_NAME
        merged["game_type"] = "battleship"
        validated = BoardGameConfig.model_validate(merged).model_dump()
        super().__init__(config=validated, seed=seed, env_id=env_id)

        self.board_size = int(self.config.get("board_size", 10))
        self.fleet_sizes = [int(s) for s in self.config.get("fleet_sizes", [5, 4, 3, 3, 2])]
        self.num_cells = self.board_size * self.board_size

        self._fleets: Dict[str, _PlayerFleet] = {
            "p0": _PlayerFleet(self.board_size),
            "p1": _PlayerFleet(self.board_size),
        }
        # Own view of shots fired at opponent: 0=unknown, 1=miss, 2=hit, 3=sunk
        self._shots: Dict[str, np.ndarray] = {
            "p0": np.zeros((self.board_size, self.board_size), dtype=np.int8),
            "p1": np.zeros((self.board_size, self.board_size), dtype=np.int8),
        }
        self._turn: str = "p0"
        self._winner: Optional[str] = None
        self._last_shot: Optional[Dict[str, Any]] = None
        self._cum_rewards: Dict[str, float] = {"p0": 0.0, "p1": 0.0}
        self._events: List[str] = []

        self._descriptors = {
            "p0": AgentDescriptor(
                agent_id="p0",
                team_id="p0",
                policy_group="fleet_alpha",
                role="Fleet Alpha",
                color=(0.18, 0.78, 0.98, 1.0),
            ),
            "p1": AgentDescriptor(
                agent_id="p1",
                team_id="p1",
                policy_group="fleet_beta",
                role="Fleet Beta",
                color=(0.98, 0.45, 0.24, 1.0),
            ),
        }
        self.reset()

    def get_agent_descriptors(self) -> Dict[str, AgentDescriptor]:
        return dict(self._descriptors)

    def get_obs_spec(self, agent_id: str) -> ObservationSpec:
        return ObservationSpec(
            vector_dim=4,
            spatial_shape=(6, self.board_size, self.board_size),
            action_mask_dim=self.num_cells,
            sensor_tags=(
                "own_fleet_plane",
                "own_damage_plane",
                "shot_miss_belief_plane",
                "shot_hit_belief_plane",
                "shot_sunk_belief_plane",
                "unshot_mask_plane",
                "legal_action_mask",
            ),
            zero_cheating_verified=True,
        )

    def get_action_spec(self, agent_id: str) -> ActionSpec:
        return ActionSpec(space_type=SpaceType.DISCRETE, n_discrete=self.num_cells)

    def get_global_state_spec(self) -> Optional[ObservationSpec]:
        return ObservationSpec(
            vector_dim=6,
            sensor_tags=("ctde_ship_counts_progress",),
            zero_cheating_verified=True,
        )

    def _build_obs_for(self, pid: str) -> AgentObservation:
        own = self._fleets[pid]
        shots = self._shots[pid]
        n = self.board_size
        planes = np.zeros((6, n, n), dtype=np.float32)

        planes[0] = (own.ship_grid >= 0).astype(np.float32)
        planes[1] = (own.hit_grid & (own.ship_grid >= 0)).astype(np.float32)
        planes[2] = (shots == 1).astype(np.float32)
        planes[3] = (shots == 2).astype(np.float32)
        planes[4] = (shots == 3).astype(np.float32)
        planes[5] = (shots == 0).astype(np.float32)

        opp_id = "p1" if pid == "p0" else "p0"
        total_ships = max(1, len(self.fleet_sizes))
        max_moves = max(1, int(self.config.get("max_moves", self.num_cells * 2)))
        vec = np.array(
            [
                float(own.remaining_ships()) / total_ships,
                float(self._fleets[opp_id].remaining_ships()) / total_ships,
                min(1.0, float(self.step_count) / max_moves),
                1.0 if self._turn == pid else 0.0,
            ],
            dtype=np.float32,
        )

        mask = (shots == 0).reshape(-1).astype(np.float32)
        if self._turn != pid or self._winner is not None or mask.sum() == 0.0:
            mask = np.zeros(self.num_cells, dtype=np.float32)
            mask[0] = 1.0

        return AgentObservation(vector=vec, spatial=planes, action_mask=mask)

    def get_global_state(self) -> Optional[Dict[str, np.ndarray]]:
        total_cells = max(1, sum(self.fleet_sizes))
        max_moves = max(1, int(self.config.get("max_moves", self.num_cells * 2)))
        return {
            "global_state": np.array(
                [
                    1.0 if self._turn == "p0" else 0.0,
                    float(self._fleets["p0"].remaining_cells()) / total_cells,
                    float(self._fleets["p1"].remaining_cells()) / total_cells,
                    float(np.sum(self._shots["p0"] > 0)) / self.num_cells,
                    float(np.sum(self._shots["p1"] > 0)) / self.num_cells,
                    min(1.0, float(self.step_count) / max_moves),
                ],
                dtype=np.float32,
            )
        }

    def _build_infos(self) -> Dict[str, Dict[str, Any]]:
        done = self._winner is not None
        return {
            "p0": {
                "is_turn": (self._turn == "p0") and not done,
                "alive": True,
                "ships_left": self._fleets["p0"].remaining_ships(),
            },
            "p1": {
                "is_turn": (self._turn == "p1") and not done,
                "alive": True,
                "ships_left": self._fleets["p1"].remaining_ships(),
            },
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, AgentObservation], Dict[str, Any]]:
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)
        self.episode_count += 1
        self.step_count = 0
        self.sim_time = 0.0
        self._fleets["p0"].place_random_fleet(self.fleet_sizes, self.rng)
        self._fleets["p1"].place_random_fleet(self.fleet_sizes, self.rng)
        self._shots["p0"].fill(0)
        self._shots["p1"].fill(0)
        self._turn = "p0" if (self.episode_count % 2 == 1) else "p1"
        self._winner = None
        self._last_shot = None
        self._cum_rewards = {"p0": 0.0, "p1": 0.0}
        self._events = [f"Match {self.episode_count}: {self._turn} opens fire"]

        obs = {"p0": self._build_obs_for("p0"), "p1": self._build_obs_for("p1")}
        return obs, self._build_infos()

    def step(self, actions: Dict[str, Any]) -> StepResult:
        rew_cfg = self.config["rewards"]
        max_moves = int(self.config.get("max_moves", self.num_cells * 2))
        shooter = self._turn
        defender = "p1" if shooter == "p0" else "p0"

        idx = int(actions.get(shooter, 0))
        r = idx // self.board_size
        c = idx % self.board_size
        rewards = {"p0": 0.0, "p1": 0.0}

        if not (0 <= r < self.board_size and 0 <= c < self.board_size) or self._shots[shooter][r, c] != 0:
            unshot = np.argwhere(self._shots[shooter] == 0)
            if unshot.size > 0:
                pick = unshot[int(self.rng.integers(0, len(unshot)))]
                r, c = int(pick[0]), int(pick[1])
                rewards[shooter] += float(self.config.get("illegal_move_penalty", -0.5))

        outcome, sunk_coords = self._fleets[defender].receive_shot(r, c)
        self.step_count += 1
        self.sim_time = float(self.step_count)

        if outcome == "miss":
            self._shots[shooter][r, c] = 1
            rewards[shooter] += float(rew_cfg.get("miss", -0.01))
            self._events.append(f"{shooter} -> ({r},{c}) MISS")
        elif outcome == "hit":
            self._shots[shooter][r, c] = 2
            rewards[shooter] += float(rew_cfg.get("hit", 0.15))
            rewards[defender] -= float(rew_cfg.get("hit", 0.15)) * 0.5
            self._events.append(f"{shooter} -> ({r},{c}) HIT!")
        else:
            self._shots[shooter][r, c] = 3
            for sr, sc in sunk_coords:
                self._shots[shooter][sr, sc] = 3
            rewards[shooter] += float(rew_cfg.get("sink", 0.45))
            rewards[defender] -= float(rew_cfg.get("sink", 0.45)) * 0.5
            self._events.append(f"{shooter} SUNK a ship (len {len(sunk_coords)})!")

        self._last_shot = {"player": shooter, "r": r, "c": c, "outcome": outcome}

        terminated = {"p0": False, "p1": False}
        truncated = {"p0": False, "p1": False}
        done = False

        if self._fleets[defender].all_sunk():
            done = True
            self._winner = shooter
            terminated = {"p0": True, "p1": True}
            rewards[shooter] += float(rew_cfg.get("win", 1.0))
            rewards[defender] += float(rew_cfg.get("loss", -1.0))
            self._events.append(f"VICTORY: {shooter} sunk entire fleet!")
        elif self.step_count >= max_moves:
            done = True
            truncated = {"p0": True, "p1": True}
            rem_p0 = self._fleets["p0"].remaining_cells()
            rem_p1 = self._fleets["p1"].remaining_cells()
            if rem_p0 > rem_p1:
                self._winner = "p0"
            elif rem_p1 > rem_p0:
                self._winner = "p1"
            else:
                self._winner = "draw"
        elif outcome == "miss":
            self._turn = defender

        self._cum_rewards["p0"] += rewards["p0"]
        self._cum_rewards["p1"] += rewards["p1"]

        obs = {"p0": self._build_obs_for("p0"), "p1": self._build_obs_for("p1")}
        g_payload = self.get_global_state()
        return StepResult(
            observations=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            infos=self._build_infos(),
            global_state=g_payload["global_state"] if g_payload else None,
            episode_done=done,
            episode_metrics={
                "winner_team": self._winner,
                "p0_remaining": self._fleets["p0"].remaining_cells(),
                "p1_remaining": self._fleets["p1"].remaining_cells(),
                "last_outcome": outcome,
            },
        )

    def build_render_frame(
        self,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        # Observer view shows both fleets clearly for human analysis (agents strictly stay blind!)
        return RenderFrame(
            env_id=self.env_id,
            env_name=self.ENV_NAME,
            category=self.CATEGORY,
            episode=self.episode_count,
            step=self.step_count,
            max_steps=int(self.config.get("max_moves", self.num_cells * 2)),
            sim_time=self.sim_time,
            phase=f"{self._turn.upper()} targeting" if self._winner is None else f"Winner: {self._winner}",
            board_state={
                "game_type": "battleship",
                "board_size": self.board_size,
                "turn": self._turn,
                "winner": self._winner,
                "p0_ships": (self._fleets["p0"].ship_grid >= 0).astype(int).tolist(),
                "p1_ships": (self._fleets["p1"].ship_grid >= 0).astype(int).tolist(),
                "p0_shots": self._shots["p0"].astype(int).tolist(),
                "p1_shots": self._shots["p1"].astype(int).tolist(),
                "p0_remaining_ships": self._fleets["p0"].remaining_ships(),
                "p1_remaining_ships": self._fleets["p1"].remaining_ships(),
                "p0_remaining_cells": self._fleets["p0"].remaining_cells(),
                "p1_remaining_cells": self._fleets["p1"].remaining_cells(),
                "last_shot": self._last_shot,
            },
            agents_hud=[
                {
                    "agent_id": "p0",
                    "role": "Fleet Alpha",
                    "active": self._turn == "p0",
                    "ships_left": self._fleets["p0"].remaining_ships(),
                    "reward": round(self._cum_rewards["p0"], 2),
                },
                {
                    "agent_id": "p1",
                    "role": "Fleet Beta",
                    "active": self._turn == "p1",
                    "ships_left": self._fleets["p1"].remaining_ships(),
                    "reward": round(self._cum_rewards["p1"], 2),
                },
            ],
            events=self._events[-8:],
        )

    def reconfigure(self, config_patch: Dict[str, Any]) -> None:
        merged = deep_merge_dicts(self.config, config_patch)
        merged["env_name"] = self.ENV_NAME
        merged["game_type"] = "battleship"
        self.config = BoardGameConfig.model_validate(merged).model_dump()
        self.board_size = int(self.config.get("board_size", 10))
        self.fleet_sizes = [int(s) for s in self.config.get("fleet_sizes", [5, 4, 3, 3, 2])]
        self.num_cells = self.board_size * self.board_size
        self._fleets = {"p0": _PlayerFleet(self.board_size), "p1": _PlayerFleet(self.board_size)}
        self._shots = {
            "p0": np.zeros((self.board_size, self.board_size), dtype=np.int8),
            "p1": np.zeros((self.board_size, self.board_size), dtype=np.int8),
        }
        self.reset()