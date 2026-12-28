"""Background multi-mode MARL TrainingEngine (Live, Turbo, Eco, Eval Test, Pause, Step)."""

from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from core.config import ConfigManager, MorphologyDNA
from core.metrics import MetricsHub, RollingWindow
from core.normalizers import MultiGroupNormalizer, RewardNormalizer
from core.plugin_registry import REGISTRY
from core.seeding import SeedManager, capture_rng_state, restore_rng_state, seed_everything
from core.storage import SandboxDatabase
from core.types import (
    AgentObservation,
    GameCategory,
    RenderFrame,
    StepResult,
    TrainingMode,
)
from core.vec_env import BaseVecEnv, make_vec_env
from rl.buffer import MultiAgentRolloutBuffer
from rl.checkpoint import CheckpointManager
from rl.elo_league import EloLeagueManager
from rl.evolution import PopulationEvolutionManager, create_random_morphology, mutate_morphology
from rl.networks import ActorCriticNetwork, collate_obs_batch
from rl.ppo_agent import PolicyGroupTrainer


class TrainingEngine:
    """Orchestrates parallel rollouts, MAPPO learning, Elo leagues, eval tests & live streaming."""

    def __init__(
        self,
        config_mgr: ConfigManager,
        db: SandboxDatabase,
        metrics: MetricsHub,
        checkpoint_mgr: CheckpointManager,
    ) -> None:
        self.config_mgr = config_mgr
        self.db = db
        self.metrics = metrics
        self.checkpoint_mgr = checkpoint_mgr

        global_cfg = config_mgr.get_global()
        self.device = torch.device(config_mgr.resolve_torch_device())
        if self.device.type == "cpu":
            cores = os.cpu_count() or 4
            torch.set_num_threads(max(1, min(3, cores // 4)))

        self.seed_mgr = SeedManager(global_cfg.seed)
        seed_everything(global_cfg.seed, global_cfg.deterministic_torch)

        self.elo_league = EloLeagueManager(global_cfg.elo, db=self.db)
        self.evolution = PopulationEvolutionManager(global_cfg.evolution)
        self.obs_normalizer = MultiGroupNormalizer(clip_value=10.0)
        self.reward_normalizers: Dict[str, RewardNormalizer] = {}

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.mode: TrainingMode = TrainingMode.PAUSED
        self.eval_mode: bool = False  # True = greedy deterministic test run (no learning noise)
        self.speed_multiplier: float = 1.0
        self.include_rays: bool = True
        self._pending_steps: int = 0
        self.active_env_name: str = global_cfg.active_env
        self.run_id: str = ""
        self.num_workers: int = global_cfg.num_workers
        self.total_steps: int = 0
        self.total_episodes: int = 0
        self.last_error: Optional[str] = None
        self.last_save_ts: float = 0.0
        self.last_update_ts: float = 0.0
        self._last_snapshot_ep: int = 0
        self._last_evo_ep: int = 0
        self._last_interim_log_step: int = 0
        self._latest_frame: Optional[RenderFrame] = None
        self._latest_frame_ts: float = 0.0

        self.vec_env: Optional[BaseVecEnv] = None
        self.trainers: Dict[str, PolicyGroupTrainer] = {}
        self.buffers: Dict[str, MultiAgentRolloutBuffer] = {}
        self._group_agents: Dict[str, List[str]] = {}
        self._current_obs: List[Dict[str, AgentObservation]] = []
        self._current_global: List[Optional[Dict[str, np.ndarray]]] = []
        self._current_infos: List[Dict[str, Any]] = []
        self._reward_windows: Dict[str, RollingWindow] = {}
        self._running_ep_rewards: Dict[str, float] = {}
        self._ep_len_window = RollingWindow(capacity=150)

        self._worker_opponents: Dict[int, Dict[str, ActorCriticNetwork]] = {}
        self._worker_opp_ids: Dict[int, Dict[str, str]] = {}

    def _recommend_sync_mode(self, env_name: str) -> bool:
        """Board games are ultra-fast in-process: avoid slow Windows spawn overhead."""
        cat = REGISTRY.get_entry(env_name).category
        return cat == GameCategory.BOARD_GAME

    def initialize_env(
        self,
        env_name: Optional[str] = None,
        num_workers: Optional[int] = None,
        auto_resume: bool = True,
        scenario_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            REGISTRY.discover_plugins()
            target_env = env_name or self.active_env_name
            if not REGISTRY.has_plugin(target_env):
                available = [p["env_name"] for p in REGISTRY.list_plugins()]
                raise KeyError(f"Environment '{target_env}' not registered. Available: {available}")

            if self.vec_env is not None:
                # Only save pre-switch checkpoint if meaningful progress was made
                if self.total_steps >= 150:
                    try:
                        self.save_checkpoint(tag="pre_switch", is_auto=True)
                    except Exception:
                        pass
                self._teardown_env()

            global_cfg = self.config_mgr.get_global()
            if scenario_override:
                scenario_cfg = self.config_mgr.update_scenario(target_env, scenario_override, persist=False)
            else:
                scenario_cfg = self.config_mgr.get_scenario_dict(target_env)

            force_sync = self._recommend_sync_mode(target_env)
            default_workers = 6 if force_sync else global_cfg.num_workers
            workers = int(num_workers if num_workers is not None else default_workers)
            workers = max(1, min(workers, max(1, os.cpu_count() or 4)))

            self.active_env_name = target_env
            self.num_workers = workers
            self.eval_mode = False
            self.run_id = f"{target_env}_{uuid.uuid4().hex[:8]}"
            self.total_steps = 0
            self.total_episodes = 0
            self._last_snapshot_ep = 0
            self._last_evo_ep = 0
            self._last_interim_log_step = 0
            self.last_error = None
            self.metrics.clear_live()
            self.metrics.bind_run(self.run_id, target_env)

            self.vec_env = make_vec_env(
                env_name=target_env,
                config=scenario_cfg,
                num_envs=workers,
                base_seed=self.seed_mgr.next_seed(),
                force_sync=(force_sync or workers == 1),
            )
            self._build_trainers_and_buffers()
            self._reset_vec_env()
            self._register_agents_in_db()
            self.db.upsert_run(
                run_id=self.run_id,
                env_name=target_env,
                scenario_name=str(scenario_cfg.get("scenario_name", target_env)),
                config=scenario_cfg,
                status="initialized",
            )

            resumed_from: Optional[str] = None
            if auto_resume:
                latest = self.checkpoint_mgr.find_latest(target_env)
                if latest is not None:
                    try:
                        self.load_checkpoint(latest["checkpoint_id"], preserve_env=True)
                        resumed_from = latest["checkpoint_id"]
                    except Exception as exc:
                        self.last_error = f"Auto-resume skipped ({latest['checkpoint_id']}): {exc}"

            self._refresh_render_frame(force=True)
            self.last_save_ts = time.time()
            self.config_mgr.update_global({"active_env": target_env}, persist=False)
            return {
                "env_name": target_env,
                "run_id": self.run_id,
                "num_workers": workers,
                "sync_in_process": force_sync,
                "device": str(self.device),
                "policy_groups": list(self.trainers.keys()),
                "resumed_from": resumed_from,
            }

    def _build_trainers_and_buffers(self) -> None:
        assert self.vec_env is not None
        ppo_cfg = self.config_mgr.get_global().ppo
        self._group_agents = {k: list(v) for k, v in self.vec_env.policy_groups.items()}
        self.trainers = {}
        self.buffers = {}
        self.reward_normalizers = {}
        self._reward_windows = {}
        self._running_ep_rewards = {}

        g_spec = self.vec_env.global_state_spec
        g_dim = g_spec.vector_dim if g_spec is not None else 0

        for grp, agent_ids in self._group_agents.items():
            ref_aid = agent_ids[0]
            obs_spec = self.vec_env.obs_specs[ref_aid]
            act_spec = self.vec_env.action_specs[ref_aid]

            self.trainers[grp] = PolicyGroupTrainer(
                group_name=grp,
                obs_spec=obs_spec,
                action_spec=act_spec,
                ppo_cfg=ppo_cfg,
                device=self.device,
                global_state_spec=g_spec,
            )
            batch_streams = self.vec_env.num_envs * len(agent_ids)
            self.buffers[grp] = MultiAgentRolloutBuffer(
                rollout_steps=ppo_cfg.rollout_steps,
                batch_streams=batch_streams,
                obs_spec=obs_spec,
                action_spec=act_spec,
                global_state_dim=g_dim,
            )
            self.obs_normalizer.ensure_group(
                grp,
                vector_dim=obs_spec.vector_dim,
                entity_feat_dim=obs_spec.entity_shape[1] if obs_spec.entity_shape else None,
            )
            self.reward_normalizers[grp] = RewardNormalizer(
                num_envs=batch_streams, gamma=ppo_cfg.gamma
            )
            self._reward_windows[grp] = RollingWindow(capacity=150)
            self._running_ep_rewards[grp] = 0.0

    def _register_agents_in_db(self) -> None:
        assert self.vec_env is not None
        morphs = self.vec_env.morphologies or {}
        for grp, agent_ids in self._group_agents.items():
            agent_key = f"{self.active_env_name}::{grp}"
            desc = self.vec_env.agent_descriptors[agent_ids[0]]
            morph = morphs.get(agent_ids[0])
            self.elo_league.ensure_agent(
                agent_key=agent_key,
                policy_group=grp,
                env_name=self.active_env_name,
                display_name=f"{grp} ({desc.role})",
                morphology=morph,
                generation=self.trainers[grp].generation,
                metadata={"team_id": desc.team_id, "role": desc.role, "slots": agent_ids},
            )

    def _reset_vec_env(self) -> None:
        assert self.vec_env is not None
        seeds = self.seed_mgr.spawn_workers(self.vec_env.num_envs)
        self._current_obs, self._current_infos, self._current_global = self.vec_env.reset(seeds=seeds)
        self._worker_opponents.clear()
        self._worker_opp_ids.clear()
        for rn in self.reward_normalizers.values():
            rn.reset()
        for grp in self._running_ep_rewards:
            self._running_ep_rewards[grp] = 0.0

    def _teardown_env(self) -> None:
        if self.vec_env is not None:
            try:
                self.vec_env.close()
            except Exception:
                pass
            self.vec_env = None
        self._worker_opponents.clear()
        self._worker_opp_ids.clear()

    def start_loop(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="marl_trainer_loop", daemon=True)
            self._thread.start()

    def shutdown(self, save_on_exit: bool = True) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=6.0)
        with self._lock:
            if save_on_exit and self.vec_env is not None and self.total_steps > 0:
                try:
                    self.save_checkpoint(tag="shutdown", is_auto=True)
                except Exception:
                    pass
            try:
                self.metrics.maybe_flush(force=True)
                if self.run_id:
                    self.db.update_run_progress(
                        self.run_id, self.total_steps, self.total_episodes, status="stopped"
                    )
            except Exception:
                pass
            self._teardown_env()

    def set_mode(self, mode: TrainingMode | str) -> Dict[str, Any]:
        target = TrainingMode(mode) if isinstance(mode, str) else mode
        with self._lock:
            self.mode = target
            if target == TrainingMode.STEP:
                self._pending_steps += 1
            if self.run_id:
                self.db.update_run_progress(
                    self.run_id, self.total_steps, self.total_episodes, status=target.value
                )
            self._wake_event.set()
            return self.get_status()

    def set_eval_mode(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.eval_mode = bool(enabled)
            if enabled:
                self.mode = TrainingMode.LIVE_SYNC
                self._reset_vec_env()
                self._refresh_render_frame(force=True)
            self._wake_event.set()
            return self.get_status()

    def request_step(self, count: int = 1) -> None:
        with self._lock:
            self._pending_steps += max(1, int(count))
            self.mode = TrainingMode.STEP
            self._wake_event.set()

    def set_speed(self, multiplier: float) -> float:
        with self._lock:
            self.speed_multiplier = float(np.clip(multiplier, 0.05, 100.0))
            return self.speed_multiplier

    def set_include_rays(self, enabled: bool) -> bool:
        with self._lock:
            self.include_rays = bool(enabled)
            self._refresh_render_frame(force=True)
            return self.include_rays

    def reset_episode_live(self) -> RenderFrame:
        with self._lock:
            if self.vec_env is None:
                raise RuntimeError("No active environment loaded.")
            self._reset_vec_env()
            for buf in self.buffers.values():
                buf.reset()
            return self._refresh_render_frame(force=True)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    mode = self.mode
                    pending = self._pending_steps
                    has_env = self.vec_env is not None

                if not has_env or mode == TrainingMode.PAUSED:
                    self._wake_event.wait(timeout=0.12)
                    self._wake_event.clear()
                    continue

                if mode == TrainingMode.STEP and pending <= 0:
                    with self._lock:
                        self.mode = TrainingMode.PAUSED
                    continue

                t0 = time.perf_counter()
                with self._lock:
                    if self.vec_env is None:
                        continue
                    # In HEADLESS_TURBO / ECO_TURBO execute mini-bursts to slash lock overhead
                    burst = 6 if mode == TrainingMode.HEADLESS_TURBO else (2 if mode == TrainingMode.ECO_TURBO else 1)
                    for _ in range(burst):
                        self._execute_one_decision_step()
                        if self.mode == TrainingMode.STEP:
                            self._pending_steps = max(0, self._pending_steps - 1)
                            if self._pending_steps == 0:
                                self.mode = TrainingMode.PAUSED
                            break

                    if self.mode in (TrainingMode.LIVE_SYNC, TrainingMode.STEP):
                        self._refresh_render_frame(force=True)

                    self.metrics.maybe_flush(force=False)
                    global_cfg = self.config_mgr.get_global()
                    if self.total_steps > 0 and (time.time() - self.last_save_ts) >= global_cfg.autosave_interval_sec:
                        self.save_checkpoint(tag="auto", is_auto=True)
                        self.last_save_ts = time.time()

                if mode == TrainingMode.LIVE_SYNC:
                    base_dt = self._target_live_dt()
                    target_dt = base_dt / max(0.05, self.speed_multiplier)
                    sleep_s = target_dt - (time.perf_counter() - t0)
                    if sleep_s > 0.002:
                        time.sleep(min(sleep_s, 0.5))
                elif mode == TrainingMode.ECO_TURBO:
                    # Gentle CPU breathing room (keeps desktop quiet & cool while still learning fast!)
                    time.sleep(0.012)

            except Exception as exc:
                self.last_error = f"{exc}\n{traceback.format_exc()[-800:]}"
                with self._lock:
                    self.mode = TrainingMode.PAUSED
                time.sleep(0.25)

    def _target_live_dt(self) -> float:
        if self.vec_env is None:
            return 0.05
        cat = REGISTRY.get_entry(self.active_env_name).category
        if cat == GameCategory.BOARD_GAME:
            return 0.38
        if cat == GameCategory.MORPHOLOGY_3D:
            return 0.04
        return 0.05

    def _normalize_obs(self, group: str, obs: AgentObservation, update: bool) -> AgentObservation:
        if not self.config_mgr.get_global().ppo.use_obs_normalization:
            return obs
        if obs.vector.size > 0:
            if update and not self.eval_mode:
                self.obs_normalizer.update_vector(group, obs.vector)
            vec = self.obs_normalizer.normalize_vector(group, obs.vector)
        else:
            vec = obs.vector
        ent = obs.entities
        if ent is not None and obs.entity_mask is not None:
            if update and not self.eval_mode:
                self.obs_normalizer.update_entities(group, ent, obs.entity_mask)
            ent = self.obs_normalizer.normalize_entities(group, ent, obs.entity_mask)
        return AgentObservation(
            vector=vec,
            spatial=obs.spatial,
            entities=ent,
            entity_mask=obs.entity_mask,
            action_mask=obs.action_mask,
        )

    def _extract_global_vector(self, env_idx: int) -> Optional[np.ndarray]:
        if env_idx >= len(self._current_global):
            return None
        g = self._current_global[env_idx]
        return g.get("global_state") if g is not None else None

    def _execute_one_decision_step(self) -> None:
        assert self.vec_env is not None
        ppo_cfg = self.config_mgr.get_global().ppo
        num_envs = self.vec_env.num_envs
        is_eval = self.eval_mode

        actions_per_env: List[Dict[str, Any]] = [{} for _ in range(num_envs)]
        step_cache: Dict[str, Dict[str, Any]] = {}
        has_global = self.vec_env.global_state_spec is not None

        for grp, agent_ids in self._group_agents.items():
            trainer = self.trainers[grp]
            norm_obs_list: List[AgentObservation] = []
            g_list: List[np.ndarray] = []
            active_flags: List[float] = []

            for env_idx in range(num_envs):
                gv = self._extract_global_vector(env_idx)
                for aid in agent_ids:
                    raw_o = self._current_obs[env_idx][aid].sanitize()
                    norm_obs_list.append(self._normalize_obs(grp, raw_o, update=not is_eval))
                    if has_global and gv is not None:
                        g_list.append(gv)
                    info_env = self._current_infos[env_idx]
                    a_info = info_env.get(aid, {}) if isinstance(info_env, dict) else {}
                    is_active = bool(a_info.get("is_turn", True)) and bool(a_info.get("alive", True))
                    active_flags.append(1.0 if is_active else 0.0)

            g_batch = np.stack(g_list, axis=0) if (has_global and len(g_list) == len(norm_obs_list)) else None
            act_out = trainer.act(norm_obs_list, global_states=g_batch, deterministic=is_eval)

            if not is_eval and self._worker_opponents:
                for env_idx, opp_map in self._worker_opponents.items():
                    if grp not in opp_map or env_idx >= num_envs:
                        continue
                    opp_net = opp_map[grp]
                    sub_indices = [
                        env_idx * len(agent_ids) + local_i for local_i in range(len(agent_ids))
                    ]
                    sub_obs = [norm_obs_list[si] for si in sub_indices]
                    with torch.no_grad():
                        sub_batch = collate_obs_batch(sub_obs, self.device)
                        opp_out = opp_net.act(sub_batch, deterministic=False)
                        opp_env_acts = opp_net.format_env_actions(
                            opp_out["actions_cont"], opp_out["actions_disc"]
                        )
                    for local_i, si in enumerate(sub_indices):
                        act_out["env_actions"][si] = opp_env_acts[local_i]
                        active_flags[si] = 0.0

            ptr = 0
            for env_idx in range(num_envs):
                for aid in agent_ids:
                    actions_per_env[env_idx][aid] = act_out["env_actions"][ptr]
                    ptr += 1

            step_cache[grp] = {
                "norm_obs": norm_obs_list,
                "g_batch": g_batch,
                "actions_cont": act_out["actions_cont"],
                "actions_disc": act_out["actions_disc"],
                "log_probs": act_out["log_probs"],
                "values": act_out["values"],
                "active_flags": np.asarray(active_flags, dtype=np.float32),
            }

        results: List[StepResult] = self.vec_env.step(actions_per_env)
        self.total_steps += num_envs
        self.metrics.record_steps(num_envs)

        for grp, agent_ids in self._group_agents.items():
            buf = self.buffers[grp]
            cache = step_cache[grp]
            rewards_arr = np.zeros(buf.batch_streams, dtype=np.float32)
            dones_arr = np.zeros(buf.batch_streams, dtype=np.float32)
            active_arr = cache["active_flags"].copy()
            trainer = self.trainers[grp]

            stream = 0
            mean_step_r = 0.0
            for env_idx in range(num_envs):
                res = results[env_idx]
                term_obs_map = res.episode_metrics.get("_terminal_obs")
                term_g = res.episode_metrics.get("_terminal_global_state")
                ep_done = res.is_episode_done()

                for aid in agent_ids:
                    r = float(res.rewards.get(aid, 0.0))
                    mean_step_r += r
                    is_term = bool(res.terminated.get(aid, False))
                    is_trunc = bool(res.truncated.get(aid, False))
                    done_flag = 1.0 if (is_term or is_trunc or ep_done) else 0.0

                    if not is_eval and is_trunc and not is_term:
                        if term_obs_map is not None and aid in term_obs_map:
                            t_obs = self._normalize_obs(grp, term_obs_map[aid].sanitize(), update=False)
                        else:
                            t_obs = self._normalize_obs(grp, res.observations[aid].sanitize(), update=False)
                        t_g = None
                        if has_global:
                            g_src = term_g if term_g is not None else res.global_state
                            if g_src is not None:
                                t_g = g_src[np.newaxis, ...]
                        v_trunc = float(trainer.compute_values([t_obs], global_states=t_g)[0])
                        r += ppo_cfg.gamma * v_trunc

                    if not is_eval and active_arr[stream] < 0.5 and (abs(r) > 1e-8 or done_flag > 0.5):
                        if env_idx not in self._worker_opponents or grp not in self._worker_opponents[env_idx]:
                            buf.route_delayed_reward(stream, r, mark_done=(done_flag > 0.5))

                    rewards_arr[stream] = r
                    dones_arr[stream] = done_flag
                    stream += 1

            self._running_ep_rewards[grp] = self._running_ep_rewards.get(grp, 0.0) + (
                mean_step_r / max(1, stream)
            )

            if not is_eval:
                if ppo_cfg.use_reward_normalization:
                    rewards_stored = self.reward_normalizers[grp].normalize(rewards_arr, dones_arr, update=True)
                else:
                    rewards_stored = rewards_arr

                buf.add_step(
                    obs_list=cache["norm_obs"],
                    global_states=cache["g_batch"],
                    actions_cont=cache["actions_cont"],
                    actions_disc=cache["actions_disc"],
                    log_probs=cache["log_probs"],
                    rewards=rewards_stored,
                    dones=dones_arr,
                    values=cache["values"],
                    active_masks=active_arr,
                )

        # Log live interim curve point before first episode ends so UI is never blank
        if self.total_episodes == 0 and (self.total_steps - self._last_interim_log_step) >= 32:
            self._last_interim_log_step = self.total_steps
            for grp, val in self._running_ep_rewards.items():
                self.metrics.log_scalar(
                    "group_reward", float(val), self.total_steps, 0, group_name=grp, persist=False
                )

        for env_idx, res in enumerate(results):
            self._current_obs[env_idx] = res.observations
            self._current_infos[env_idx] = res.infos
            if res.global_state is not None:
                self._current_global[env_idx] = {
                    "global_state": res.global_state,
                    "global_entities": res.global_entities,  # type: ignore[dict-item]
                    "global_entity_mask": res.global_entity_mask,  # type: ignore[dict-item]
                }
            ep_summary = res.episode_metrics.get("_episode_summary")
            if ep_summary is not None:
                self._handle_episode_complete(env_idx, ep_summary)

        if not is_eval and any(buf.full for buf in self.buffers.values()):
            self._run_ppo_updates()

    def _handle_episode_complete(self, env_idx: int, summary: Dict[str, Any]) -> None:
        if self.eval_mode:
            return
        self.total_episodes += 1
        self.metrics.record_episodes(1)
        ep_steps = int(summary["steps"])
        self._ep_len_window.push(ep_steps)
        self.metrics.log_scalar("episode_length", ep_steps, self.total_steps, self.total_episodes)

        team_rewards = summary.get("team_rewards", {})
        agent_rewards = summary.get("agent_rewards", {})
        agent_survival = summary.get("agent_survival", {})
        winner_team = summary.get("winner_team")

        for team_id, tr in team_rewards.items():
            self.metrics.log_scalar(
                "episode_reward", float(tr), self.total_steps, self.total_episodes, group_name=team_id
            )

        rewards_by_key: Dict[str, float] = {}
        survival_by_key: Dict[str, int] = {}
        scores_by_key: Dict[str, float] = {}
        team_to_keys: Dict[str, List[str]] = {}

        for grp, agent_ids in self._group_agents.items():
            key = f"{self.active_env_name}::{grp}"
            grp_rew = float(np.mean([agent_rewards.get(aid, 0.0) for aid in agent_ids]))
            grp_surv = int(np.mean([agent_survival.get(aid, ep_steps) for aid in agent_ids]))
            self._reward_windows[grp].push(grp_rew)
            self._running_ep_rewards[grp] = 0.0
            rewards_by_key[key] = grp_rew
            survival_by_key[key] = grp_surv
            scores_by_key[key] = grp_rew
            self.evolution.record_fitness(grp, grp_rew)
            self.metrics.log_scalar(
                "group_reward", grp_rew, self.total_steps, self.total_episodes, group_name=grp
            )
            assert self.vec_env is not None
            t_id = self.vec_env.agent_descriptors[agent_ids[0]].team_id
            team_to_keys.setdefault(t_id, []).append(key)

        teams = list(team_to_keys.keys())
        if len(teams) == 2:
            ta, tb = teams[0], teams[1]
            self.elo_league.record_team_match(
                run_id=self.run_id,
                env_name=self.active_env_name,
                episode=self.total_episodes,
                step=self.total_steps,
                team_a_keys=team_to_keys[ta],
                team_b_keys=team_to_keys[tb],
                winner=winner_team,
                team_a_label=ta,
                team_b_label=tb,
                duration_steps=ep_steps,
                rewards_by_key=rewards_by_key,
                survival_by_key=survival_by_key,
                metadata=summary.get("custom_stats", {}),
            )
        elif len(teams) > 2 or len(self._group_agents) > 1:
            all_keys = [f"{self.active_env_name}::{grp}" for grp in self._group_agents]
            self.elo_league.record_ffa_match(
                run_id=self.run_id,
                env_name=self.active_env_name,
                episode=self.total_episodes,
                step=self.total_steps,
                agent_keys=all_keys,
                scores_by_key=scores_by_key,
                rewards_by_key=rewards_by_key,
                survival_by_key=survival_by_key,
                duration_steps=ep_steps,
            )

        for grp in self._group_agents:
            key = f"{self.active_env_name}::{grp}"
            self.metrics.log_scalar(
                "elo_rating",
                self.elo_league.get_rating(key),
                self.total_steps,
                self.total_episodes,
                group_name=grp,
            )

        elo_cfg = self.config_mgr.get_global().elo
        if (self.total_episodes - self._last_snapshot_ep) >= elo_cfg.league_snapshot_interval_episodes:
            self._last_snapshot_ep = self.total_episodes
            for grp, tr in self.trainers.items():
                key = f"{self.active_env_name}::{grp}"
                self.elo_league.add_snapshot(
                    policy_group=grp,
                    env_name=self.active_env_name,
                    generation=tr.generation,
                    episode=self.total_episodes,
                    step=self.total_steps,
                    elo_rating=self.elo_league.get_rating(key),
                    weights_cpu=tr.export_weights_cpu(),
                )

        if self.vec_env is not None and self.vec_env.num_envs >= 2 and len(self._group_agents) >= 2:
            if env_idx == self.vec_env.num_envs - 1:
                self._assign_league_opponent(env_idx)

        evo_cfg = self.config_mgr.get_global().evolution
        if evo_cfg.enabled and (self.total_episodes - self._last_evo_ep) >= evo_cfg.generation_interval_episodes:
            self._last_evo_ep = self.total_episodes
            evo_res = self.evolution.step_generation(self.trainers, self.seed_mgr.rng)
            if evo_res is not None:
                self.metrics.log_scalar(
                    "evolution_generation",
                    float(evo_res["generation"]),
                    self.total_steps,
                    self.total_episodes,
                )

        if self.total_episodes % 5 == 0 and self.run_id:
            self.db.update_run_progress(self.run_id, self.total_steps, self.total_episodes)

    def _assign_league_opponent(self, env_idx: int) -> None:
        self._worker_opponents.pop(env_idx, None)
        self._worker_opp_ids.pop(env_idx, None)
        mode = self.elo_league.sample_opponent_mode(self.seed_mgr.rng)
        if mode != "hof":
            return
        groups = list(self._group_agents.keys())
        opp_grp = str(self.seed_mgr.rng.choice(groups))
        snap = self.elo_league.sample_hof_snapshot(opp_grp, self.seed_mgr.rng)
        if snap is None:
            return
        net = self.trainers[opp_grp].create_opponent_copy(snap.weights_cpu)
        self._worker_opponents[env_idx] = {opp_grp: net}
        self._worker_opp_ids[env_idx] = {opp_grp: snap.snapshot_id}

    def _run_ppo_updates(self) -> None:
        assert self.vec_env is not None
        ppo_cfg = self.config_mgr.get_global().ppo
        has_global = self.vec_env.global_state_spec is not None

        for grp, agent_ids in self._group_agents.items():
            buf = self.buffers[grp]
            trainer = self.trainers[grp]
            if not buf.full:
                continue

            next_obs: List[AgentObservation] = []
            next_g: List[np.ndarray] = []
            for env_idx in range(self.vec_env.num_envs):
                gv = self._extract_global_vector(env_idx)
                for aid in agent_ids:
                    o = self._normalize_obs(grp, self._current_obs[env_idx][aid].sanitize(), update=False)
                    next_obs.append(o)
                    if has_global and gv is not None:
                        next_g.append(gv)

            g_batch = np.stack(next_g, axis=0) if (has_global and len(next_g) == len(next_obs)) else None
            last_values = trainer.compute_values(next_obs, global_states=g_batch)
            last_dones = buf.dones[buf.ptr - 1]
            buf.compute_gae(
                last_values=last_values,
                last_dones=last_dones,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
                normalize=ppo_cfg.normalize_advantages,
            )

            stats = trainer.update(buf, global_step=self.total_steps, rng=self.seed_mgr.rng)
            buf.reset()
            self.last_update_ts = time.time()

            for k in (
                "policy_loss",
                "value_loss",
                "entropy",
                "approx_kl",
                "clip_fraction",
                "explained_var",
                "lr",
                "entropy_coef",
            ):
                self.metrics.log_scalar(k, stats[k], self.total_steps, self.total_episodes, group_name=grp)

    def _refresh_render_frame(self, force: bool = False) -> RenderFrame:
        assert self.vec_env is not None
        now = time.time()
        min_gap = 1.0 / max(5.0, float(self.config_mgr.get_global().broadcast_fps))
        if not force and self._latest_frame is not None and (now - self._latest_frame_ts) < min_gap:
            return self._latest_frame
        frame = self.vec_env.get_render_frame(env_idx=0, include_rays=self.include_rays, detail_level="full")
        self._latest_frame = frame
        self._latest_frame_ts = now
        return frame

    def get_live_frame_dict(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self.vec_env is None:
                return None
            frame = self._refresh_render_frame(force=False)
            payload = frame.to_dict()
            payload["mode"] = self.mode.value
            payload["eval_mode"] = self.eval_mode
            payload["speed"] = self.speed_multiplier
            payload["total_steps"] = self.total_steps
            payload["total_episodes"] = self.total_episodes
            return payload

    def reconfigure_scenario(self, patch: Dict[str, Any], persist: bool = False) -> Dict[str, Any]:
        with self._lock:
            updated_cfg = self.config_mgr.update_scenario(self.active_env_name, patch, persist=persist)
            if self.vec_env is None:
                return updated_cfg

            old_sigs = {grp: tr.spec_signature() for grp, tr in self.trainers.items()}
            self._current_obs, self._current_infos, self._current_global = self.vec_env.reconfigure(updated_cfg)

            new_groups = {k: list(v) for k, v in self.vec_env.policy_groups.items()}
            dims_changed = set(new_groups.keys()) != set(old_sigs.keys())
            if not dims_changed:
                for grp, aids in new_groups.items():
                    ref_aid = aids[0]
                    new_sig = {
                        "obs": self.vec_env.obs_specs[ref_aid].to_dict(),
                        "action": self.vec_env.action_specs[ref_aid].to_dict(),
                        "global": (
                            self.vec_env.global_state_spec.to_dict()
                            if self.vec_env.global_state_spec
                            else None
                        ),
                    }
                    if new_sig != old_sigs[grp]:
                        dims_changed = True
                        break

            if dims_changed:
                old_states = {grp: tr.state_dict() for grp, tr in self.trainers.items()}
                self._build_trainers_and_buffers()
                for grp, tr in self.trainers.items():
                    if grp in old_states:
                        tr.load_state_dict(old_states[grp])
                self._register_agents_in_db()
            else:
                for buf in self.buffers.values():
                    buf.reset()
            self._refresh_render_frame(force=True)
            return updated_cfg

    def update_morphology(self, agent_id: str, dna_dict: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            validated = MorphologyDNA.model_validate(dna_dict).model_dump()
            if self.vec_env is None:
                raise RuntimeError("No active environment loaded.")
            res = self.vec_env.set_morphology(agent_id, validated)  # type: ignore[attr-defined]
            old_states = {grp: tr.state_dict() for grp, tr in self.trainers.items()}
            self._build_trainers_and_buffers()
            for grp, tr in self.trainers.items():
                if grp in old_states:
                    tr.load_state_dict(old_states[grp])
            self._reset_vec_env()
            self._register_agents_in_db()
            self._refresh_render_frame(force=True)
            self.db.save_morphology_preset(
                preset_id=validated["dna_id"],
                name=validated["name"],
                dna=validated,
            )
            return {
                "agent_id": agent_id,
                "dna": validated,
                "env_morphologies": res.get("morphologies", {}),
            }

    def generate_and_apply_random_morphology(self, agent_id: str) -> Dict[str, Any]:
        with self._lock:
            dna = create_random_morphology(rng=self.seed_mgr.rng)
            return self.update_morphology(agent_id, dna)

    def mutate_and_apply_morphology(self, agent_id: str, mutation_rate: float = 0.3) -> Dict[str, Any]:
        with self._lock:
            if self.vec_env is None:
                raise RuntimeError("No active environment loaded.")
            morphs = self.vec_env.morphologies
            if agent_id not in morphs:
                raise KeyError(f"Agent '{agent_id}' has no editable morphology.")
            gen = self.evolution.generation + 1
            mutated = mutate_morphology(
                morphs[agent_id], mutation_rate=mutation_rate, rng=self.seed_mgr.rng, generation=gen
            )
            return self.update_morphology(agent_id, mutated)

    def _mean_overall_reward(self) -> float:
        vals = [w.summary()["mean"] for w in self._reward_windows.values() if w.summary()["count"] > 0]
        if vals:
            return float(np.mean(vals))
        interim = list(self._running_ep_rewards.values())
        return float(np.mean(interim)) if interim else 0.0

    def save_checkpoint(
        self,
        tag: str = "manual",
        is_auto: bool = False,
        notes: str = "",
        is_pinned: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.vec_env is None:
                raise RuntimeError("Cannot save checkpoint: no active environment.")
            payload = {
                "format_version": 2,
                "env_name": self.active_env_name,
                "run_id": self.run_id,
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "last_snapshot_ep": self._last_snapshot_ep,
                "last_evo_ep": self._last_evo_ep,
                "global_config": self.config_mgr.get_global().model_dump(),
                "scenario_config": self.config_mgr.get_scenario_dict(self.active_env_name),
                "policy_states": {grp: tr.state_dict() for grp, tr in self.trainers.items()},
                "obs_normalizer": self.obs_normalizer.state_dict(),
                "reward_normalizers": {k: v.state_dict() for k, v in self.reward_normalizers.items()},
                "elo_league": self.elo_league.state_dict(),
                "evolution": self.evolution.state_dict(),
                "metrics_hub": self.metrics.state_dict(),
                "seed_manager": self.seed_mgr.state_dict(),
                "rng_state": capture_rng_state(self.seed_mgr.rng),
                "env_rng_states": self.vec_env.get_rng_states(),
            }
            self.metrics.maybe_flush(force=True)
            info = self.checkpoint_mgr.save(
                payload=payload,
                env_name=self.active_env_name,
                run_id=self.run_id,
                tag=tag,
                is_auto=is_auto,
                mean_reward=self._mean_overall_reward(),
                notes=notes,
                is_pinned=is_pinned,
            )
            self.last_save_ts = time.time()
            return info

    def load_checkpoint(self, checkpoint_id: str, preserve_env: bool = False) -> Dict[str, Any]:
        with self._lock:
            bundle = self.checkpoint_mgr.load(checkpoint_id, verify_checksum=True)
            saved_env = str(bundle["env_name"])
            saved_cfg = bundle.get("scenario_config", {})

            if not preserve_env and (self.vec_env is None or self.active_env_name != saved_env):
                self.initialize_env(
                    env_name=saved_env,
                    auto_resume=False,
                    scenario_override=saved_cfg if saved_cfg else None,
                )
            elif saved_cfg and self.vec_env is not None:
                self.config_mgr.update_scenario(saved_env, saved_cfg, persist=False)
                self._current_obs, self._current_infos, self._current_global = self.vec_env.reconfigure(saved_cfg)
                self._build_trainers_and_buffers()

            restored_groups: List[str] = []
            skipped_groups: List[str] = []
            from core.config import PPOConfig
            saved_ppo_raw = bundle.get("global_config", {}).get("ppo")
            for grp, st in bundle.get("policy_states", {}).items():
                if grp not in self.trainers:
                    skipped_groups.append(grp)
                    continue
                if self.trainers[grp].load_state_dict(st):
                    restored_groups.append(grp)
                    continue
                # Fallback: rebuild group with checkpoint's exact saved PPO architecture so old progress is NEVER lost
                try:
                    ckpt_ppo_dict = st.get("ppo_cfg") or saved_ppo_raw
                    if ckpt_ppo_dict:
                        ckpt_ppo = PPOConfig.model_validate(ckpt_ppo_dict)
                        tr_old = self.trainers[grp]
                        rebuilt = PolicyGroupTrainer(
                            group_name=grp,
                            obs_spec=tr_old.obs_spec,
                            action_spec=tr_old.action_spec,
                            ppo_cfg=ckpt_ppo,
                            device=self.device,
                            global_state_spec=tr_old.global_state_spec,
                        )
                        if rebuilt.load_state_dict(st):
                            self.trainers[grp] = rebuilt
                            restored_groups.append(grp)
                            continue
                except Exception:
                    pass
                skipped_groups.append(grp)

            if restored_groups:
                if "obs_normalizer" in bundle:
                    self.obs_normalizer.load_state_dict(bundle["obs_normalizer"])
                for grp, rn_st in bundle.get("reward_normalizers", {}).items():
                    if grp in self.reward_normalizers:
                        self.reward_normalizers[grp].load_state_dict(rn_st)
                if "elo_league" in bundle:
                    self.elo_league.load_state_dict(bundle["elo_league"])
                if "evolution" in bundle:
                    self.evolution.load_state_dict(bundle["evolution"])
                if "metrics_hub" in bundle:
                    self.metrics.load_state_dict(bundle["metrics_hub"])
                if "seed_manager" in bundle:
                    self.seed_mgr.load_state_dict(bundle["seed_manager"])
                if "rng_state" in bundle:
                    restore_rng_state(bundle["rng_state"], self.seed_mgr.rng)
                self.total_steps = int(bundle.get("total_steps", 0))
                self.total_episodes = int(bundle.get("total_episodes", 0))
                self._last_snapshot_ep = int(bundle.get("last_snapshot_ep", self.total_episodes))
                self._last_evo_ep = int(bundle.get("last_evo_ep", self.total_episodes))
                self.run_id = str(bundle.get("run_id", self.run_id))
                self.metrics.bind_run(self.run_id, self.active_env_name)

            self._register_agents_in_db()
            self._refresh_render_frame(force=True)
            return {
                "checkpoint_id": checkpoint_id,
                "env_name": self.active_env_name,
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "restored_groups": restored_groups,
                "skipped_groups": skipped_groups,
            }

    def get_overview(self) -> Dict[str, Any]:
        """Aggregates progress across ALL 4 AI modules for the Main Menu dashboard."""
        REGISTRY.discover_plugins()
        plugins = REGISTRY.list_plugins()
        modules = []
        for p in plugins:
            name = p["env_name"]
            ckpts = self.db.list_checkpoints(env_name=name, limit=5)
            agents = self.db.get_leaderboard(env_name=name, sort_by="elo_rating", limit=10)
            runs = self.db.list_runs(env_name=name, limit=5)
            best_ckpt = ckpts[0] if ckpts else None
            total_steps = int(best_ckpt["total_steps"]) if best_ckpt else (int(runs[0]["total_steps"]) if runs else 0)
            total_eps = int(best_ckpt["total_episodes"]) if best_ckpt else (int(runs[0]["total_episodes"]) if runs else 0)
            if name == self.active_env_name:
                total_steps = max(total_steps, self.total_steps)
                total_eps = max(total_eps, self.total_episodes)
            top_elo = max([float(a["elo_rating"]) for a in agents], default=1200.0)
            best_win = max([float(a["win_rate"]) for a in agents], default=0.0)
            last_reward = float(best_ckpt["mean_reward"]) if best_ckpt else 0.0
            if name == self.active_env_name and self.total_steps > 0:
                last_reward = self._mean_overall_reward()
            modules.append(
                {
                    "env_name": name,
                    "display_name": p["display_name"],
                    "category": p["category"],
                    "description": p["description"],
                    "is_active": name == self.active_env_name,
                    "total_steps": total_steps,
                    "total_episodes": total_eps,
                    "top_elo": round(top_elo, 0),
                    "best_win_rate": round(best_win * 100.0, 1),
                    "last_reward": round(last_reward, 2),
                    "checkpoints_count": len(ckpts),
                    "agents_count": len(agents),
                    "agents": agents[:4],
                }
            )
        return {
            "active_env": self.active_env_name,
            "mode": self.mode.value,
            "eval_mode": self.eval_mode,
            "modules": modules,
            "top_agents": self.db.get_leaderboard(sort_by="elo_rating", limit=12),
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            group_info = {}
            for grp, tr in self.trainers.items():
                key = f"{self.active_env_name}::{grp}"
                group_info[grp] = {
                    "generation": tr.generation,
                    "updates": tr.update_count,
                    "samples_seen": tr.total_samples_seen,
                    "elo": round(self.elo_league.get_rating(key), 1),
                    "mean_reward": (
                        self._reward_windows[grp].summary()["mean"]
                        if grp in self._reward_windows and self._reward_windows[grp].summary()["count"] > 0
                        else round(self._running_ep_rewards.get(grp, 0.0), 3)
                    ),
                    "obs_dim": tr.obs_spec.vector_dim,
                    "action_type": tr.action_spec.space_type.value,
                    "agents": self._group_agents.get(grp, []),
                }
            return {
                "active_env": self.active_env_name,
                "run_id": self.run_id,
                "mode": self.mode.value,
                "eval_mode": self.eval_mode,
                "speed_multiplier": self.speed_multiplier,
                "include_rays": self.include_rays,
                "num_workers": self.num_workers,
                "device": str(self.device),
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "mean_episode_length": self._ep_len_window.summary()["mean"],
                "mean_reward": round(self._mean_overall_reward(), 4),
                "sps": round(self.metrics.sps_tracker.rate(), 1),
                "eps": round(self.metrics.eps_tracker.rate(), 2),
                "policy_groups": group_info,
                "evolution_generation": self.evolution.generation,
                "hof_count": len(self.elo_league.list_hof_summaries()),
                "morphologies": self.vec_env.morphologies if self.vec_env is not None else {},
                "last_save_ts": round(self.last_save_ts, 2),
                "last_error": self.last_error,
            }