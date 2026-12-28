"""Windows-safe multiprocessing SubprocVecEnv & SyncVecEnv with auto-reset support."""

from __future__ import annotations

import atexit
import importlib
import multiprocessing as mp
import time
import traceback
from abc import ABC, abstractmethod
from multiprocessing.connection import Connection
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.plugin_registry import REGISTRY, MARLEnvironment
from core.seeding import derive_worker_seeds
from core.types import (
    ActionSpec,
    AgentDescriptor,
    AgentObservation,
    EpisodeSummary,
    ObservationSpec,
    RenderFrame,
    StepResult,
)


def _accumulate_episode_tracker(
    env: MARLEnvironment,
    tracker: Dict[str, Any],
    result: StepResult,
) -> EpisodeSummary:
    descriptors = env.get_agent_descriptors()
    team_rewards: Dict[str, float] = {}
    for aid, r in result.rewards.items():
        tracker["agent_rewards"][aid] = tracker["agent_rewards"].get(aid, 0.0) + float(r)
    for aid, desc in descriptors.items():
        team_rewards[desc.team_id] = team_rewards.get(desc.team_id, 0.0) + tracker["agent_rewards"].get(aid, 0.0)
    duration = max(0.0, time.perf_counter() - tracker["start_ts"])
    winner = result.episode_metrics.get("winner_team")
    return EpisodeSummary(
        episode_id=env.episode_count,
        env_name=env.ENV_NAME,
        scenario_name=str(env.config.get("scenario_name", env.ENV_NAME)),
        steps=tracker["steps"],
        duration_sec=duration,
        team_rewards=team_rewards,
        agent_rewards=dict(tracker["agent_rewards"]),
        agent_survival=dict(tracker["agent_survival"]),
        winner_team=winner,
        custom_stats=dict(result.episode_metrics),
    )


def _new_episode_tracker(env: MARLEnvironment) -> Dict[str, Any]:
    aids = list(env.get_agent_descriptors().keys())
    return {
        "steps": 0,
        "start_ts": time.perf_counter(),
        "agent_rewards": {aid: 0.0 for aid in aids},
        "agent_survival": {aid: 0 for aid in aids},
        "alive": {aid: True for aid in aids},
    }


def _step_with_autoreset(
    env: MARLEnvironment,
    tracker: Dict[str, Any],
    actions: Dict[str, Any],
) -> Tuple[StepResult, Dict[str, Any]]:
    result = env.step(actions)
    tracker["steps"] += 1
    for aid in tracker["agent_rewards"]:
        tracker["agent_rewards"][aid] += float(result.rewards.get(aid, 0.0))
        if tracker["alive"].get(aid, True):
            tracker["agent_survival"][aid] += 1
        if result.terminated.get(aid, False) or result.truncated.get(aid, False):
            tracker["alive"][aid] = False

    if result.is_episode_done():
        # Preserve terminal transition details before auto-resetting
        terminal_obs = {aid: obs.copy() for aid, obs in result.observations.items()}
        terminal_global = (
            result.global_state.copy() if result.global_state is not None else None
        )
        duration = max(0.0, time.perf_counter() - tracker["start_ts"])
        descriptors = env.get_agent_descriptors()
        team_rewards: Dict[str, float] = {}
        for aid, desc in descriptors.items():
            team_rewards[desc.team_id] = team_rewards.get(desc.team_id, 0.0) + tracker["agent_rewards"].get(aid, 0.0)
        summary = EpisodeSummary(
            episode_id=env.episode_count,
            env_name=env.ENV_NAME,
            scenario_name=str(env.config.get("scenario_name", env.ENV_NAME)),
            steps=tracker["steps"],
            duration_sec=duration,
            team_rewards=team_rewards,
            agent_rewards=dict(tracker["agent_rewards"]),
            agent_survival=dict(tracker["agent_survival"]),
            winner_team=result.episode_metrics.get("winner_team"),
            custom_stats=dict(result.episode_metrics),
        )

        fresh_obs, _ = env.reset()
        fresh_global = env.get_global_state()
        tracker = _new_episode_tracker(env)

        result.observations = fresh_obs
        if fresh_global is not None:
            result.global_state = fresh_global.get("global_state", result.global_state)
            result.global_entities = fresh_global.get("global_entities", result.global_entities)
            result.global_entity_mask = fresh_global.get("global_entity_mask", result.global_entity_mask)

        result.episode_metrics = dict(result.episode_metrics)
        result.episode_metrics["_episode_summary"] = summary.to_dict()
        result.episode_metrics["_terminal_obs"] = terminal_obs
        result.episode_metrics["_terminal_global_state"] = terminal_global

    return result, tracker


def _vec_env_worker(
    remote: Connection,
    parent_remote: Connection,
    env_name: str,
    config: Dict[str, Any],
    seed: int,
    env_id: int,
    plugin_modules: Tuple[str, ...],
) -> None:
    """Top-level spawn-safe worker loop for parallel headless MARL simulation."""
    parent_remote.close()
    env: Optional[MARLEnvironment] = None
    try:
        for mod_name in plugin_modules:
            importlib.import_module(mod_name)
        if not REGISTRY.has_plugin(env_name):
            REGISTRY.discover_plugins()
        env = REGISTRY.create(env_name, config=config, seed=seed, env_id=env_id)
        tracker = _new_episode_tracker(env)

        while True:
            cmd, data = remote.recv()
            if cmd == "ping":
                remote.send(("ok", env_id))
            elif cmd == "get_specs":
                payload = {
                    "env_name": env.ENV_NAME,
                    "descriptors": env.get_agent_descriptors(),
                    "obs_specs": {aid: env.get_obs_spec(aid) for aid in env.get_agent_descriptors()},
                    "action_specs": {aid: env.get_action_spec(aid) for aid in env.get_agent_descriptors()},
                    "global_state_spec": env.get_global_state_spec(),
                    "policy_groups": env.get_policy_groups(),
                    "morphologies": env.get_morphologies(),
                }
                remote.send(("ok", payload))
            elif cmd == "reset":
                reset_seed, options = data
                obs, info = env.reset(seed=reset_seed, options=options)
                g_state = env.get_global_state()
                tracker = _new_episode_tracker(env)
                remote.send(("ok", (obs, info, g_state)))
            elif cmd == "step":
                result, tracker = _step_with_autoreset(env, tracker, data)
                remote.send(("ok", result))
            elif cmd == "render":
                include_rays, detail_level = data
                frame = env.build_render_frame(include_rays=include_rays, detail_level=detail_level)
                remote.send(("ok", frame))
            elif cmd == "reconfigure":
                env.reconfigure(data)
                obs, info = env.reset()
                g_state = env.get_global_state()
                tracker = _new_episode_tracker(env)
                payload = {
                    "descriptors": env.get_agent_descriptors(),
                    "obs_specs": {aid: env.get_obs_spec(aid) for aid in env.get_agent_descriptors()},
                    "action_specs": {aid: env.get_action_spec(aid) for aid in env.get_agent_descriptors()},
                    "global_state_spec": env.get_global_state_spec(),
                    "policy_groups": env.get_policy_groups(),
                    "morphologies": env.get_morphologies(),
                    "obs": obs,
                    "info": info,
                    "global_state": g_state,
                }
                remote.send(("ok", payload))
            elif cmd == "set_morphology":
                agent_id, dna = data
                env.set_morphology(agent_id, dna)
                obs, info = env.reset()
                g_state = env.get_global_state()
                tracker = _new_episode_tracker(env)
                remote.send(
                    (
                        "ok",
                        {
                            "obs": obs,
                            "info": info,
                            "global_state": g_state,
                            "obs_specs": {aid: env.get_obs_spec(aid) for aid in env.get_agent_descriptors()},
                            "action_specs": {aid: env.get_action_spec(aid) for aid in env.get_agent_descriptors()},
                            "morphologies": env.get_morphologies(),
                        },
                    )
                )
            elif cmd == "get_snapshot":
                remote.send(("ok", env.get_state_snapshot()))
            elif cmd == "load_snapshot":
                env.load_state_snapshot(data)
                remote.send(("ok", True))
            elif cmd == "get_rng":
                remote.send(("ok", env.get_rng_state()))
            elif cmd == "set_rng":
                env.set_rng_state(data)
                remote.send(("ok", True))
            elif cmd == "close":
                remote.send(("ok", True))
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd}")
    except EOFError:
        pass
    except BaseException:
        tb = traceback.format_exc()
        try:
            remote.send(("err", tb))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            remote.close()
        except Exception:
            pass


class BaseVecEnv(ABC):
    """Common interface for synchronous and multiprocessing vectorized MARL envs."""

    num_envs: int
    env_name: str
    agent_descriptors: Dict[str, AgentDescriptor]
    obs_specs: Dict[str, ObservationSpec]
    action_specs: Dict[str, ActionSpec]
    global_state_spec: Optional[ObservationSpec]
    policy_groups: Dict[str, List[str]]
    morphologies: Dict[str, Dict[str, Any]]

    @abstractmethod
    def reset(
        self,
        seeds: Optional[Sequence[Optional[int]]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, AgentObservation]], List[Dict[str, Any]], List[Optional[Dict[str, np.ndarray]]]]:
        pass

    @abstractmethod
    def step_async(self, actions_per_env: Sequence[Dict[str, Any]]) -> None:
        pass

    @abstractmethod
    def step_wait(self) -> List[StepResult]:
        pass

    def step(self, actions_per_env: Sequence[Dict[str, Any]]) -> List[StepResult]:
        self.step_async(actions_per_env)
        return self.step_wait()

    @abstractmethod
    def get_render_frame(
        self,
        env_idx: int = 0,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        pass

    @abstractmethod
    def reconfigure(
        self, config_patch: Dict[str, Any]
    ) -> Tuple[List[Dict[str, AgentObservation]], List[Dict[str, Any]], List[Optional[Dict[str, np.ndarray]]]]:
        pass

    @abstractmethod
    def get_state_snapshot(self, env_idx: int = 0) -> Dict[str, Any]:
        pass

    @abstractmethod
    def load_state_snapshot(self, env_idx: int, snapshot: Dict[str, Any]) -> None:
        pass

    @abstractmethod
    def get_rng_states(self) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def set_rng_states(self, states: Sequence[Dict[str, Any]]) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass

    def __enter__(self) -> "BaseVecEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class SyncVecEnv(BaseVecEnv):
    """Single-process vectorized MARL environment for live mode and low-latency debugging."""

    def __init__(
        self,
        env_name: str,
        config: Optional[Dict[str, Any]] = None,
        num_envs: int = 1,
        base_seed: int = 42,
    ) -> None:
        self.num_envs = max(1, int(num_envs))
        self.env_name = env_name
        seeds = derive_worker_seeds(base_seed, self.num_envs)
        self.envs: List[MARLEnvironment] = [
            REGISTRY.create(env_name, config=config, seed=seeds[i], env_id=i)
            for i in range(self.num_envs)
        ]
        self._trackers = [_new_episode_tracker(e) for e in self.envs]
        self._pending_results: Optional[List[StepResult]] = None
        self._sync_specs()

    def _sync_specs(self) -> None:
        ref = self.envs[0]
        self.agent_descriptors = ref.get_agent_descriptors()
        self.obs_specs = {aid: ref.get_obs_spec(aid) for aid in self.agent_descriptors}
        self.action_specs = {aid: ref.get_action_spec(aid) for aid in self.agent_descriptors}
        self.global_state_spec = ref.get_global_state_spec()
        self.policy_groups = ref.get_policy_groups()
        self.morphologies = ref.get_morphologies()

    def reset(
        self,
        seeds: Optional[Sequence[Optional[int]]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, AgentObservation]], List[Dict[str, Any]], List[Optional[Dict[str, np.ndarray]]]]:
        obs_list, info_list, global_list = [], [], []
        for idx, env in enumerate(self.envs):
            sd = seeds[idx] if seeds is not None else None
            obs, info = env.reset(seed=sd, options=options)
            obs_list.append(obs)
            info_list.append(info)
            global_list.append(env.get_global_state())
            self._trackers[idx] = _new_episode_tracker(env)
        return obs_list, info_list, global_list

    def step_async(self, actions_per_env: Sequence[Dict[str, Any]]) -> None:
        if len(actions_per_env) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} action dicts, got {len(actions_per_env)}")
        results: List[StepResult] = []
        for idx, env in enumerate(self.envs):
            res, self._trackers[idx] = _step_with_autoreset(env, self._trackers[idx], actions_per_env[idx])
            results.append(res)
        self._pending_results = results

    def step_wait(self) -> List[StepResult]:
        if self._pending_results is None:
            raise RuntimeError("step_wait called before step_async")
        out = self._pending_results
        self._pending_results = None
        return out

    def get_render_frame(
        self,
        env_idx: int = 0,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        return self.envs[env_idx].build_render_frame(include_rays=include_rays, detail_level=detail_level)

    def reconfigure(
        self, config_patch: Dict[str, Any]
    ) -> Tuple[List[Dict[str, AgentObservation]], List[Dict[str, Any]], List[Optional[Dict[str, np.ndarray]]]]:
        obs_list, info_list, global_list = [], [], []
        for idx, env in enumerate(self.envs):
            env.reconfigure(config_patch)
            obs, info = env.reset()
            obs_list.append(obs)
            info_list.append(info)
            global_list.append(env.get_global_state())
            self._trackers[idx] = _new_episode_tracker(env)
        self._sync_specs()
        return obs_list, info_list, global_list

    def set_morphology(self, agent_id: str, dna: Dict[str, Any]) -> Dict[str, Any]:
        for idx, env in enumerate(self.envs):
            env.set_morphology(agent_id, dna)
            env.reset()
            self._trackers[idx] = _new_episode_tracker(env)
        self._sync_specs()
        return {"morphologies": self.morphologies}

    def get_state_snapshot(self, env_idx: int = 0) -> Dict[str, Any]:
        return self.envs[env_idx].get_state_snapshot()

    def load_state_snapshot(self, env_idx: int, snapshot: Dict[str, Any]) -> None:
        self.envs[env_idx].load_state_snapshot(snapshot)

    def get_rng_states(self) -> List[Dict[str, Any]]:
        return [env.get_rng_state() for env in self.envs]

    def set_rng_states(self, states: Sequence[Dict[str, Any]]) -> None:
        for idx, env in enumerate(self.envs):
            if idx < len(states):
                env.set_rng_state(states[idx])

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass


class SubprocVecEnv(BaseVecEnv):
    """Parallel Windows-spawn-safe headless environment pool communicating via duplex pipes."""

    def __init__(
        self,
        env_name: str,
        config: Optional[Dict[str, Any]] = None,
        num_envs: int = 4,
        base_seed: int = 42,
        wait_timeout_sec: float = 30.0,
    ) -> None:
        self.num_envs = max(1, int(num_envs))
        self.env_name = env_name
        self.wait_timeout_sec = float(wait_timeout_sec)
        self._closed = False
        self._waiting = False

        ctx = mp.get_context("spawn")
        seeds = derive_worker_seeds(base_seed, self.num_envs)
        plugin_modules = REGISTRY.get_loaded_modules()
        cfg_copy = dict(config or {})

        self.remotes: List[Connection] = []
        self.work_remotes: List[Connection] = []
        self.processes: List[mp.Process] = []

        for idx in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_vec_env_worker,
                args=(child_conn, parent_conn, env_name, cfg_copy, seeds[idx], idx, plugin_modules),
                name=f"marl_worker_{env_name}_{idx}",
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self.remotes.append(parent_conn)
            self.work_remotes.append(child_conn)
            self.processes.append(proc)

        atexit.register(self.close)
        try:
            self.remotes[0].send(("get_specs", None))
            specs = self._recv(0)
            self.agent_descriptors = specs["descriptors"]
            self.obs_specs = specs["obs_specs"]
            self.action_specs = specs["action_specs"]
            self.global_state_spec = specs["global_state_spec"]
            self.policy_groups = specs["policy_groups"]
            self.morphologies = specs["morphologies"]
        except Exception:
            self.close()
            raise

    def _recv(self, idx: int) -> Any:
        remote = self.remotes[idx]
        if not remote.poll(self.wait_timeout_sec):
            raise TimeoutError(
                f"Worker {idx} ({self.env_name}) timed out after {self.wait_timeout_sec}s."
            )
        status, payload = remote.recv()
        if status == "err":
            raise RuntimeError(f"Remote worker {idx} ({self.env_name}) crashed:\n{payload}")
        return payload

    def reset(
        self,
        seeds: Optional[Sequence[Optional[int]]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, AgentObservation]], List[Dict[str, Any]], List[Optional[Dict[str, np.ndarray]]]]:
        for idx, remote in enumerate(self.remotes):
            sd = seeds[idx] if seeds is not None else None
            remote.send(("reset", (sd, options)))
        obs_list, info_list, global_list = [], [], []
        for idx in range(self.num_envs):
            obs, info, g_state = self._recv(idx)
            obs_list.append(obs)
            info_list.append(info)
            global_list.append(g_state)
        return obs_list, info_list, global_list

    def step_async(self, actions_per_env: Sequence[Dict[str, Any]]) -> None:
        if len(actions_per_env) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} action dicts, got {len(actions_per_env)}")
        for remote, act in zip(self.remotes, actions_per_env):
            remote.send(("step", act))
        self._waiting = True

    def step_wait(self) -> List[StepResult]:
        if not self._waiting:
            raise RuntimeError("step_wait called before step_async")
        try:
            return [self._recv(idx) for idx in range(self.num_envs)]
        finally:
            self._waiting = False

    def get_render_frame(
        self,
        env_idx: int = 0,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        self.remotes[env_idx].send(("render", (include_rays, detail_level)))
        return self._recv(env_idx)

    def reconfigure(
        self, config_patch: Dict[str, Any]
    ) -> Tuple[List[Dict[str, AgentObservation]], List[Dict[str, Any]], List[Optional[Dict[str, np.ndarray]]]]:
        for remote in self.remotes:
            remote.send(("reconfigure", config_patch))
        obs_list, info_list, global_list = [], [], []
        last_payload: Optional[Dict[str, Any]] = None
        for idx in range(self.num_envs):
            payload = self._recv(idx)
            last_payload = payload
            obs_list.append(payload["obs"])
            info_list.append(payload["info"])
            global_list.append(payload["global_state"])
        if last_payload is not None:
            self.agent_descriptors = last_payload["descriptors"]
            self.obs_specs = last_payload["obs_specs"]
            self.action_specs = last_payload["action_specs"]
            self.global_state_spec = last_payload["global_state_spec"]
            self.policy_groups = last_payload["policy_groups"]
            self.morphologies = last_payload["morphologies"]
        return obs_list, info_list, global_list

    def set_morphology(self, agent_id: str, dna: Dict[str, Any]) -> Dict[str, Any]:
        for remote in self.remotes:
            remote.send(("set_morphology", (agent_id, dna)))
        last_payload: Dict[str, Any] = {}
        for idx in range(self.num_envs):
            last_payload = self._recv(idx)
        if last_payload:
            self.obs_specs = last_payload["obs_specs"]
            self.action_specs = last_payload["action_specs"]
            self.morphologies = last_payload["morphologies"]
        return last_payload

    def get_state_snapshot(self, env_idx: int = 0) -> Dict[str, Any]:
        self.remotes[env_idx].send(("get_snapshot", None))
        return self._recv(env_idx)

    def load_state_snapshot(self, env_idx: int, snapshot: Dict[str, Any]) -> None:
        self.remotes[env_idx].send(("load_snapshot", snapshot))
        self._recv(env_idx)

    def get_rng_states(self) -> List[Dict[str, Any]]:
        for remote in self.remotes:
            remote.send(("get_rng", None))
        return [self._recv(idx) for idx in range(self.num_envs)]

    def set_rng_states(self, states: Sequence[Dict[str, Any]]) -> None:
        count = min(self.num_envs, len(states))
        for idx in range(count):
            self.remotes[idx].send(("set_rng", states[idx]))
        for idx in range(count):
            self._recv(idx)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self.processes:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        for remote in self.remotes:
            try:
                remote.close()
            except Exception:
                pass
        self.remotes.clear()
        self.processes.clear()


def make_vec_env(
    env_name: str,
    config: Optional[Dict[str, Any]] = None,
    num_envs: int = 1,
    base_seed: int = 42,
    force_sync: bool = False,
) -> BaseVecEnv:
    """Factory picking SyncVecEnv for single/live instances and SubprocVecEnv for turbo parallel runs."""
    if force_sync or int(num_envs) <= 1:
        return SyncVecEnv(env_name=env_name, config=config, num_envs=num_envs, base_seed=base_seed)
    return SubprocVecEnv(env_name=env_name, config=config, num_envs=num_envs, base_seed=base_seed)
