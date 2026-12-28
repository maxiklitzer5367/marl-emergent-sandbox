"""3D Physics Hide & Seek MARL Environment (Fast Lazy-Rays, Intrinsic Exploration Rewards)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np

from core.config import HideAndSeekConfig, deep_merge_dicts
from core.plugin_registry import MARLEnvironment, REGISTRY
from core.types import (
    ActionSpec,
    AgentDescriptor,
    AgentObservation,
    GameCategory,
    ObservationSpec,
    RenderConstraint,
    RenderFrame,
    RenderRay,
    SpaceType,
    StepResult,
)
from envs.hide_and_seek.arena_generator import ArenaBlueprint, generate_hide_and_seek_arena
from envs.mujoco_utils import (
    cast_ray_fan,
    extract_render_geoms,
    line_of_sight_clear,
    mj_name_to_id,
    normalize_angle,
    quat_to_yaw,
    world_to_local_2d,
    yaw_to_quat,
)


@REGISTRY.register
class HideAndSeekEnv(MARLEnvironment):
    """Emergent Multi-Agent Hide & Seek with movable/lockable crates, barricades & ramps."""

    ENV_NAME = "hide_and_seek"
    DISPLAY_NAME = "3D Physics Hide & Seek"
    CATEGORY = GameCategory.PHYSICS_3D
    DESCRIPTION = (
        "Team-based MuJoCo arena with raw raycast vision, visible-only entity sets, "
        "movable/lockable obstacles and climbable ramps. Zero scripted hints."
    )
    VERSION = "2.0.0"

    SCALAR_OBS_PREFIX = 15
    ENTITY_FEAT_DIM = 12

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        env_id: int = 0,
    ) -> None:
        base_cfg = HideAndSeekConfig().model_dump()
        merged = deep_merge_dicts(base_cfg, config or {})
        validated = HideAndSeekConfig.model_validate(merged).model_dump()
        super().__init__(config=validated, seed=seed, env_id=env_id)

        self.blueprint: Optional[ArenaBlueprint] = None
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None

        self._body_ids: Dict[str, int] = {}
        self._qpos_adr: Dict[str, int] = {}
        self._qvel_adr: Dict[str, int] = {}
        self._body_mass: Dict[str, float] = {}

        self.locked_bodies: Set[str] = set()
        self.locked_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.grab_map: Dict[str, str] = {}
        self._lock_cooldown: Dict[str, int] = {}
        self._visited_cells: Dict[str, Set[Tuple[int, int]]] = {}

        self._seen_hiders: Set[str] = set()
        self._last_sight_links: List[Tuple[str, str]] = []
        self._last_events: List[str] = []
        self._agent_cum_rewards: Dict[str, float] = {}
        self._hider_seen_frames = 0
        self._hider_hidden_frames = 0
        self._last_lock_log = ""

        self._sync_agent_roster()
        self._rebuild_world()

    def _sync_agent_roster(self) -> None:
        self._num_seekers = int(self.config["num_seekers"])
        self._num_hiders = int(self.config["num_hiders"])
        self._seeker_ids = [f"seeker_{i}" for i in range(self._num_seekers)]
        self._hider_ids = [f"hider_{i}" for i in range(self._num_hiders)]
        self._all_ids = self._hider_ids + self._seeker_ids
        self._descriptors: Dict[str, AgentDescriptor] = {}

        for aid in self._hider_ids:
            self._descriptors[aid] = AgentDescriptor(
                agent_id=aid,
                team_id="hiders",
                policy_group="hiders",
                role="Hider",
                color=(0.18, 0.72, 1.0, 1.0),
                metadata={"can_lock": bool(self.config.get("allow_lock", True))},
            )
        for aid in self._seeker_ids:
            self._descriptors[aid] = AgentDescriptor(
                agent_id=aid,
                team_id="seekers",
                policy_group="seekers",
                role="Seeker",
                color=(0.98, 0.28, 0.34, 1.0),
                metadata={"can_lock": False},
            )

    def _vector_obs_dim(self) -> int:
        return self.SCALAR_OBS_PREFIX + 4 * int(self.config["num_rays"])

    def _global_state_dim(self) -> int:
        max_movables = (
            int(self.config["num_boxes"])
            + int(self.config["num_elongated_boxes"])
            + int(self.config["num_ramps"])
        )
        return 4 + len(self._all_ids) * 7 + max_movables * 6

    def get_agent_descriptors(self) -> Dict[str, AgentDescriptor]:
        return dict(self._descriptors)

    def get_obs_spec(self, agent_id: str) -> ObservationSpec:
        return ObservationSpec(
            vector_dim=self._vector_obs_dim(),
            entity_shape=(int(self.config["max_entities_obs"]), self.ENTITY_FEAT_DIM),
            sensor_tags=(
                "local_velocity",
                "heading_cos_sin",
                "angular_velocity",
                "own_height",
                "normalized_room_coords",
                "phase_timers",
                "grab_sensor_state",
                "raycast_lidar_4ch",
                "visible_fov_los_entities",
            ),
            zero_cheating_verified=True,
        )

    def get_action_spec(self, agent_id: str) -> ActionSpec:
        return ActionSpec(
            space_type=SpaceType.HYBRID,
            continuous_dim=3,
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            nvec=(2, 2),
        )

    def get_global_state_spec(self) -> Optional[ObservationSpec]:
        return ObservationSpec(
            vector_dim=self._global_state_dim(),
            sensor_tags=("ctde_critic_global_state",),
            zero_cheating_verified=True,
        )

    def _rebuild_world(self) -> None:
        self.blueprint = generate_hide_and_seek_arena(self.config, self.rng)
        self.model = mujoco.MjModel.from_xml_string(self.blueprint.xml_string)
        self.data = mujoco.MjData(self.model)
        self._cache_mj_indices()
        self.locked_bodies.clear()
        self.locked_poses.clear()
        self.grab_map.clear()
        self._lock_cooldown = {aid: 0 for aid in self._all_ids}
        self._visited_cells = {aid: set() for aid in self._all_ids}
        self._agent_cum_rewards = {aid: 0.0 for aid in self._all_ids}
        mujoco.mj_forward(self.model, self.data)
        for _ in range(3):
            self._stabilize_agents_upright()
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def _cache_mj_indices(self) -> None:
        assert self.model is not None and self.blueprint is not None
        self._body_ids.clear()
        self._qpos_adr.clear()
        self._qvel_adr.clear()
        self._body_mass.clear()
        for b_name in self._all_ids + self.blueprint.movable_body_names:
            bid = mj_name_to_id(self.model, mujoco.mjtObj.mjOBJ_BODY, b_name)
            jid = mj_name_to_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{b_name}_fj")
            if bid >= 0 and jid >= 0:
                self._body_ids[b_name] = bid
                self._qpos_adr[b_name] = int(self.model.jnt_qposadr[jid])
                self._qvel_adr[b_name] = int(self.model.jnt_dofadr[jid])
                self._body_mass[b_name] = float(self.model.body_mass[bid])

    def _get_body_pos_quat(self, b_name: str) -> Tuple[np.ndarray, np.ndarray]:
        assert self.data is not None
        adr = self._qpos_adr[b_name]
        return self.data.qpos[adr : adr + 3].copy(), self.data.qpos[adr + 3 : adr + 7].copy()

    def _get_body_vel(self, b_name: str) -> Tuple[np.ndarray, np.ndarray]:
        assert self.data is not None
        vadr = self._qvel_adr[b_name]
        return self.data.qvel[vadr : vadr + 3].copy(), self.data.qvel[vadr + 3 : vadr + 6].copy()

    def _stabilize_agents_upright(self) -> None:
        assert self.data is not None
        for aid in self._all_ids:
            adr = self._qpos_adr[aid]
            vadr = self._qvel_adr[aid]
            yaw = quat_to_yaw(self.data.qpos[adr + 3 : adr + 7])
            self.data.qpos[adr + 3 : adr + 7] = yaw_to_quat(yaw)
            self.data.qvel[vadr + 3] = 0.0
            self.data.qvel[vadr + 4] = 0.0
            if self.data.qpos[adr + 2] < 0.55:
                self.data.qpos[adr + 2] = 0.585
                if self.data.qvel[vadr + 2] < 0.0:
                    self.data.qvel[vadr + 2] = 0.0

    def _enforce_locked_bodies(self) -> None:
        assert self.data is not None
        for b_name in self.locked_bodies:
            pose = self.locked_poses.get(b_name)
            if pose is None:
                continue
            adr = self._qpos_adr[b_name]
            vadr = self._qvel_adr[b_name]
            self.data.qpos[adr : adr + 3] = pose[0]
            self.data.qpos[adr + 3 : adr + 7] = pose[1]
            self.data.qvel[vadr : vadr + 6] = 0.0

    def _clamp_simulation_finite(self) -> None:
        assert self.data is not None
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            np.nan_to_num(self.data.qpos, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.nan_to_num(self.data.qvel, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(self.data.qvel, -16.0, 16.0, out=self.data.qvel)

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
        self._hider_seen_frames = 0
        self._hider_hidden_frames = 0
        self._last_lock_log = ""
        self._last_events = [f"Ep {self.episode_count}: Prep Phase"]
        self._seen_hiders.clear()
        self._last_sight_links.clear()

        if self.model is None or self.config.get("randomize_on_reset", True) or (
            options and options.get("rebuild", False)
        ):
            self._rebuild_world()
        else:
            assert self.model is not None and self.data is not None
            mujoco.mj_resetData(self.model, self.data)
            self.locked_bodies.clear()
            self.locked_poses.clear()
            self.grab_map.clear()
            self._lock_cooldown = {aid: 0 for aid in self._all_ids}
            self._visited_cells = {aid: set() for aid in self._all_ids}
            self._agent_cum_rewards = {aid: 0.0 for aid in self._all_ids}
            if self.blueprint is not None:
                for b_name, (x, y, z, yaw) in self.blueprint.initial_poses.items():
                    adr = self._qpos_adr[b_name]
                    self.data.qpos[adr : adr + 3] = [x, y, z]
                    self.data.qpos[adr + 3 : adr + 7] = yaw_to_quat(yaw)
            mujoco.mj_forward(self.model, self.data)

        # Mark initial spawn tiles visited so agents aren't rewarded for standing at spawn
        for aid in self._all_ids:
            p, _ = self._get_body_pos_quat(aid)
            self._visited_cells[aid].add((int(math.floor(p[0] / 2.0)), int(math.floor(p[1] / 2.0))))

        self._update_sight_state()
        obs = self._build_all_observations(record_rays=False)
        infos = {
            aid: {"is_turn": True, "alive": True, "team": self._descriptors[aid].team_id}
            for aid in self._all_ids
        }
        return obs, infos

    def _parse_action(self, raw_act: Any) -> Tuple[np.ndarray, int, int]:
        if isinstance(raw_act, dict):
            cont = np.asarray(raw_act.get("continuous", np.zeros(3)), dtype=np.float32).reshape(-1)
            disc = raw_act.get("discrete", (0, 0))
            if isinstance(disc, (list, tuple, np.ndarray)) and len(disc) >= 2:
                grab_b, lock_b = int(disc[0]), int(disc[1])
            elif isinstance(disc, (int, np.integer)):
                grab_b, lock_b = int(disc) & 1, (int(disc) >> 1) & 1
            else:
                grab_b, lock_b = 0, 0
        else:
            cont = np.asarray(raw_act, dtype=np.float32).reshape(-1)
            grab_b, lock_b = 0, 0
        if cont.size < 3:
            padded = np.zeros(3, dtype=np.float32)
            padded[: cont.size] = cont
            cont = padded
        return np.clip(cont[:3], -1.0, 1.0), int(grab_b > 0), int(lock_b > 0)

    def _find_nearest_movable(self, origin: np.ndarray, max_radius: float, allow_locked: bool) -> Optional[str]:
        assert self.blueprint is not None
        best_name: Optional[str] = None
        best_dist = float(max_radius)
        for b_name in self.blueprint.movable_body_names:
            if not allow_locked and b_name in self.locked_bodies:
                continue
            b_pos, _ = self._get_body_pos_quat(b_name)
            d = float(np.linalg.norm(b_pos[:2] - origin[:2]))
            if d < best_dist:
                best_dist = d
                best_name = b_name
        return best_name

    def _handle_discrete_interactions(
        self,
        agent_id: str,
        grab_btn: int,
        lock_btn: int,
        is_prep: bool,
    ) -> None:
        is_hider = agent_id in self._hider_ids
        if is_prep and not is_hider:
            return

        pos, _ = self._get_body_pos_quat(agent_id)
        if bool(self.config.get("allow_grab", True)) and grab_btn == 1:
            cur_obj = self.grab_map.get(agent_id)
            if cur_obj is not None:
                if cur_obj in self.locked_bodies:
                    self.grab_map.pop(agent_id, None)
                else:
                    obj_pos, _ = self._get_body_pos_quat(cur_obj)
                    if float(np.linalg.norm(obj_pos[:2] - pos[:2])) > (float(self.config["grab_radius"]) + 1.2):
                        self.grab_map.pop(agent_id, None)
            else:
                cand = self._find_nearest_movable(
                    pos, float(self.config["grab_radius"]), allow_locked=False
                )
                if cand is not None and cand not in self.grab_map.values():
                    self.grab_map[agent_id] = cand
        else:
            self.grab_map.pop(agent_id, None)

        if self._lock_cooldown.get(agent_id, 0) > 0:
            self._lock_cooldown[agent_id] -= 1
        elif bool(self.config.get("allow_lock", True)) and is_hider and lock_btn == 1:
            cand = self._find_nearest_movable(
                pos, float(self.config["lock_radius"]), allow_locked=True
            )
            if cand is not None:
                if cand in self.locked_bodies:
                    self.locked_bodies.remove(cand)
                    self.locked_poses.pop(cand, None)
                    msg = f"{agent_id} unlocked {cand}"
                else:
                    o_pos, o_quat = self._get_body_pos_quat(cand)
                    self.locked_bodies.add(cand)
                    self.locked_poses[cand] = (o_pos.copy(), o_quat.copy())
                    for k in [ak for ak, bv in self.grab_map.items() if bv == cand]:
                        self.grab_map.pop(k, None)
                    msg = f"{agent_id} locked {cand}"
                if msg != self._last_lock_log:
                    self._last_events.append(msg)
                    self._last_lock_log = msg
                self._lock_cooldown[agent_id] = 22

    def step(self, actions: Dict[str, Any]) -> StepResult:
        assert self.model is not None and self.data is not None and self.blueprint is not None
        prep_steps = int(self.config.get("prep_phase_steps", 24))
        max_steps = int(self.config.get("max_steps", 140))
        frame_skip = int(self.config.get("frame_skip", 3))
        max_speed = float(self.config.get("agent_max_speed", 4.8))
        turn_speed = float(self.config.get("agent_turn_speed", 5.5))
        is_prep = self.step_count < prep_steps

        if self.step_count == prep_steps and prep_steps > 0:
            self._last_events.append("HUNT PHASE STARTED")

        parsed = {aid: self._parse_action(actions.get(aid, np.zeros(3))) for aid in self._all_ids}
        for aid, (_cont, grab_b, lock_b) in parsed.items():
            self._handle_discrete_interactions(aid, grab_b, lock_b, is_prep)

        for _ in range(frame_skip):
            self.data.xfrc_applied[:] = 0.0
            for aid in self._all_ids:
                bid = self._body_ids[aid]
                vadr = self._qvel_adr[aid]
                pos, quat = self._get_body_pos_quat(aid)
                yaw = quat_to_yaw(quat)
                mass = self._body_mass[aid]

                if is_prep and aid in self._seeker_ids:
                    self.data.qvel[vadr : vadr + 6] = 0.0
                    continue

                cont, _, _ = parsed[aid]
                fwd_cmd, strafe_cmd, turn_cmd = float(cont[0]), float(cont[1]), float(cont[2])
                c_y, s_y = math.cos(yaw), math.sin(yaw)
                target_vx = (c_y * fwd_cmd - s_y * strafe_cmd) * max_speed
                target_vy = (s_y * fwd_cmd + c_y * strafe_cmd) * max_speed
                cur_vx = float(self.data.qvel[vadr])
                cur_vy = float(self.data.qvel[vadr + 1])

                fx = np.clip((target_vx - cur_vx) * mass * 11.0, -90.0, 90.0)
                fy = np.clip((target_vy - cur_vy) * mass * 11.0, -90.0, 90.0)
                self.data.xfrc_applied[bid, 0] += fx
                self.data.xfrc_applied[bid, 1] += fy
                self.data.qvel[vadr + 5] = turn_cmd * turn_speed

                grabbed = self.grab_map.get(aid)
                if grabbed is not None and grabbed not in self.locked_bodies:
                    ob_id = self._body_ids[grabbed]
                    ob_pos, _ = self._get_body_pos_quat(grabbed)
                    ob_lin, _ = self._get_body_vel(grabbed)
                    ag_lin, _ = self._get_body_vel(aid)
                    anchor = np.array(
                        [pos[0] + c_y * 1.35, pos[1] + s_y * 1.35, ob_pos[2]], dtype=np.float64
                    )
                    err = anchor - ob_pos
                    err[2] = 0.0
                    rel_v = ag_lin - ob_lin
                    rel_v[2] = 0.0
                    tether_f = np.clip(err * 95.0 + rel_v * 14.0, -75.0, 75.0)
                    self.data.xfrc_applied[ob_id, :2] += tether_f[:2]
                    self.data.xfrc_applied[bid, :2] -= tether_f[:2] * 0.55

            self._stabilize_agents_upright()
            self._enforce_locked_bodies()
            mujoco.mj_step(self.model, self.data)
            self._stabilize_agents_upright()
            self._enforce_locked_bodies()
            self._clamp_simulation_finite()

        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        self.sim_time += frame_skip * float(self.model.opt.timestep)

        self._update_sight_state()

        # Improved Zero-Cheating goal + intrinsic spatial exploration rewards
        rew_cfg = self.config["rewards"]
        mix = float(rew_cfg.get("team_reward_mix", 0.65))
        explore_bonus = float(rew_cfg.get("exploration_cell_bonus", 0.035))
        turn_pen = float(rew_cfg.get("turn_smooth_penalty", -0.004))
        any_hider_seen = len(self._seen_hiders) > 0
        half = self.blueprint.half_size

        rewards: Dict[str, float] = {aid: 0.0 for aid in self._all_ids}

        # Intrinsic count-based exploration (pure novelty, zero knowledge of opponents/objects)
        for aid in self._all_ids:
            if is_prep and aid in self._seeker_ids:
                continue
            pos, _ = self._get_body_pos_quat(aid)
            cell = (int(math.floor(pos[0] / 2.0)), int(math.floor(pos[1] / 2.0)))
            if cell not in self._visited_cells[aid]:
                self._visited_cells[aid].add(cell)
                if aid in self._seeker_ids or is_prep:
                    rewards[aid] += explore_bonus
            # Tiny anti-jitter smoothness penalty on frantic spinning
            cont, _, _ = parsed[aid]
            rewards[aid] += turn_pen * float(cont[2] * cont[2])

        if self.step_count > prep_steps:
            if any_hider_seen:
                self._hider_seen_frames += 1
            else:
                self._hider_hidden_frames += 1

            h_team = float(rew_cfg["hider_seen_per_step"] if any_hider_seen else rew_cfg["hider_hidden_per_step"])
            s_team = float(rew_cfg["seeker_seeing_per_step"] if any_hider_seen else rew_cfg["seeker_blind_per_step"])

            for aid in self._hider_ids:
                indiv = float(
                    rew_cfg["hider_seen_per_step"]
                    if (aid in self._seen_hiders)
                    else rew_cfg["hider_hidden_per_step"]
                )
                r = mix * h_team + (1.0 - mix) * indiv
                pos, _ = self._get_body_pos_quat(aid)
                if abs(pos[0]) > half + 0.5 or abs(pos[1]) > half + 0.5:
                    r += float(rew_cfg.get("hider_out_of_bounds_penalty", -1.5))
                rewards[aid] += r

            for aid in self._seeker_ids:
                sees_someone = any(s_id == aid for s_id, _h_id in self._last_sight_links)
                indiv = float(rew_cfg["seeker_seeing_per_step"] if sees_someone else rew_cfg["seeker_blind_per_step"])
                r = mix * s_team + (1.0 - mix) * indiv
                pos, _ = self._get_body_pos_quat(aid)
                if abs(pos[0]) > half + 0.5 or abs(pos[1]) > half + 0.5:
                    r += float(rew_cfg.get("seeker_out_of_bounds_penalty", -1.5))
                rewards[aid] += r

        truncated_all = self.step_count >= max_steps
        winner_team: Optional[str] = None
        if truncated_all:
            if self._hider_hidden_frames > self._hider_seen_frames:
                winner_team = "hiders"
            elif self._hider_seen_frames > self._hider_hidden_frames:
                winner_team = "seekers"
            else:
                winner_team = "draw"

            wb = float(rew_cfg.get("win_bonus", 4.0))
            lp = float(rew_cfg.get("loss_penalty", -3.0))
            if winner_team == "hiders":
                for aid in self._hider_ids:
                    rewards[aid] += wb
                for aid in self._seeker_ids:
                    rewards[aid] += lp
            elif winner_team == "seekers":
                for aid in self._seeker_ids:
                    rewards[aid] += wb
                for aid in self._hider_ids:
                    rewards[aid] += lp

        for aid, r in rewards.items():
            self._agent_cum_rewards[aid] = self._agent_cum_rewards.get(aid, 0.0) + float(r)

        obs = self._build_all_observations(record_rays=False)
        terminated = {aid: False for aid in self._all_ids}
        truncated = {aid: truncated_all for aid in self._all_ids}
        infos = {
            aid: {
                "is_turn": not (is_prep and aid in self._seeker_ids),
                "alive": True,
                "team": self._descriptors[aid].team_id,
                "seen": aid in self._seen_hiders,
                "grabbing": self.grab_map.get(aid),
            }
            for aid in self._all_ids
        }
        g_payload = self.get_global_state()
        return StepResult(
            observations=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            infos=infos,
            global_state=g_payload["global_state"] if g_payload else None,
            episode_done=truncated_all,
            episode_metrics={
                "winner_team": winner_team,
                "hider_hidden_frames": self._hider_hidden_frames,
                "hider_seen_frames": self._hider_seen_frames,
                "locked_objects": len(self.locked_bodies),
                "active_grabs": len(self.grab_map),
                "phase": "prep" if self.step_count < prep_steps else "hunt",
            },
        )

    def _update_sight_state(self) -> None:
        assert self.model is not None and self.data is not None
        self._seen_hiders.clear()
        self._last_sight_links.clear()
        if self.step_count < int(self.config.get("prep_phase_steps", 24)):
            return
        fov_rad = math.radians(float(self.config.get("vision_fov_deg", 135.0)))
        fov_cos = math.cos(0.5 * fov_rad)
        max_dist = float(self.config.get("ray_max_dist", 16.0))
        for s_id in self._seeker_ids:
            s_pos, s_quat = self._get_body_pos_quat(s_id)
            s_yaw = quat_to_yaw(s_quat)
            s_eye = s_pos + np.array([0.0, 0.0, 0.25], dtype=np.float64)
            s_bid = self._body_ids[s_id]
            for h_id in self._hider_ids:
                h_pos, _ = self._get_body_pos_quat(h_id)
                h_eye = h_pos + np.array([0.0, 0.0, 0.22], dtype=np.float64)
                if line_of_sight_clear(
                    self.model,
                    self.data,
                    s_eye,
                    h_eye,
                    source_body_id=s_bid,
                    target_body_id=self._body_ids[h_id],
                    fov_cos_half=fov_cos,
                    source_yaw=s_yaw,
                    max_dist=max_dist,
                ):
                    self._seen_hiders.add(h_id)
                    self._last_sight_links.append((s_id, h_id))

    def _compute_visual_rays_only(self) -> List[RenderRay]:
        """Lightweight ray fan strictly for live human observer (never runs on headless workers)."""
        assert self.model is not None and self.data is not None and self.blueprint is not None
        prep_steps = int(self.config.get("prep_phase_steps", 24))
        is_prep = self.step_count < prep_steps
        num_rays = int(self.config["num_rays"])
        max_dist = float(self.config["ray_max_dist"])
        fov_rad = math.radians(float(self.config["vision_fov_deg"]))
        rays: List[RenderRay] = []
        for aid in self._all_ids:
            if is_prep and aid in self._seeker_ids:
                continue
            pos, quat = self._get_body_pos_quat(aid)
            eye = pos + np.array([0.0, 0.0, 0.25], dtype=np.float64)
            _, r_list = cast_ray_fan(
                self.model,
                self.data,
                agent_id=aid,
                origin=eye,
                yaw=quat_to_yaw(quat),
                num_rays=num_rays,
                max_dist=max_dist,
                fov_rad=fov_rad,
                body_exclude=self._body_ids[aid],
                geom_meta=self.blueprint.geom_meta,
                record_visual=True,
            )
            rays.extend(r_list)
        return rays

    def _build_agent_obs(self, agent_id: str, record_rays: bool = False) -> AgentObservation:
        assert self.model is not None and self.data is not None and self.blueprint is not None
        half = self.blueprint.half_size
        wall_h = max(1.0, self.blueprint.wall_height)
        prep_steps = int(self.config.get("prep_phase_steps", 24))
        max_steps = max(1, int(self.config.get("max_steps", 140)))
        num_rays = int(self.config["num_rays"])
        max_dist = float(self.config["ray_max_dist"])
        fov_rad = math.radians(float(self.config["vision_fov_deg"]))
        fov_cos = math.cos(0.5 * fov_rad)
        max_ent = int(self.config["max_entities_obs"])

        pos, quat = self._get_body_pos_quat(agent_id)
        lin, ang = self._get_body_vel(agent_id)
        yaw = quat_to_yaw(quat)
        l_vx, l_vy = world_to_local_2d((0.0, 0.0), yaw, (lin[0], lin[1]))

        is_prep = 1.0 if self.step_count < prep_steps else 0.0
        prep_rem = max(0.0, float(prep_steps - self.step_count) / max(1, prep_steps))
        time_rem = max(0.0, float(max_steps - self.step_count) / max_steps)

        grabbed_body = self.grab_map.get(agent_id)
        grab_dist = 0.0
        if grabbed_body is not None:
            gp, _ = self._get_body_pos_quat(grabbed_body)
            grab_dist = float(np.linalg.norm(gp[:2] - pos[:2]) / max(1.0, float(self.config["grab_radius"])))

        scalars = np.array(
            [
                l_vx / 5.0,
                l_vy / 5.0,
                float(lin[2]) / 5.0,
                math.cos(yaw),
                math.sin(yaw),
                float(ang[2]) / 5.0,
                float(pos[2]) / wall_h,
                float(pos[0]) / half,
                float(pos[1]) / half,
                is_prep,
                prep_rem,
                time_rem,
                1.0 if grabbed_body is not None else 0.0,
                grab_dist,
                1.0 if agent_id in self._seeker_ids else 0.0,
            ],
            dtype=np.float32,
        )

        eye = pos + np.array([0.0, 0.0, 0.25], dtype=np.float64)
        self_bid = self._body_ids[agent_id]
        if is_prep > 0.5 and agent_id in self._seeker_ids:
            ray_feats = np.zeros(num_rays * 4, dtype=np.float32)
        else:
            ray_feats, _ = cast_ray_fan(
                self.model,
                self.data,
                agent_id=agent_id,
                origin=eye,
                yaw=yaw,
                num_rays=num_rays,
                max_dist=max_dist,
                fov_rad=fov_rad,
                body_exclude=self_bid,
                geom_meta=self.blueprint.geom_meta,
                record_visual=False,
            )

        vec = np.concatenate([scalars, ray_feats], axis=0).astype(np.float32)
        entities = np.zeros((max_ent, self.ENTITY_FEAT_DIM), dtype=np.float32)
        entity_mask = np.zeros((max_ent,), dtype=np.float32)

        if not (is_prep > 0.5 and agent_id in self._seeker_ids):
            candidates: List[Tuple[float, np.ndarray]] = []
            for b_name in [a for a in self._all_ids if a != agent_id] + self.blueprint.movable_body_names:
                t_pos, t_quat = self._get_body_pos_quat(b_name)
                dist_xy = float(np.linalg.norm(t_pos[:2] - pos[:2]))
                if dist_xy > max_dist:
                    continue
                is_teammate = (
                    (agent_id in self._hider_ids and b_name in self._hider_ids)
                    or (agent_id in self._seeker_ids and b_name in self._seeker_ids)
                )
                if not is_teammate:
                    t_eye = t_pos + np.array([0.0, 0.0, 0.22], dtype=np.float64)
                    if not line_of_sight_clear(
                        self.model,
                        self.data,
                        eye,
                        t_eye,
                        source_body_id=self_bid,
                        target_body_id=self._body_ids[b_name],
                        fov_cos_half=fov_cos,
                        source_yaw=yaw,
                        max_dist=max_dist,
                    ):
                        continue
                t_lin, _ = self._get_body_vel(b_name)
                rx, ry = world_to_local_2d(pos[:2], yaw, t_pos[:2])
                rvx, rvy = world_to_local_2d((0.0, 0.0), yaw, (t_lin[0] - lin[0], t_lin[1] - lin[1]))
                rel_yaw = normalize_angle(quat_to_yaw(t_quat) - yaw)
                feat = np.array(
                    [
                        rx / half,
                        ry / half,
                        float(t_pos[2] - pos[2]) / wall_h,
                        rvx / 5.0,
                        rvy / 5.0,
                        math.cos(rel_yaw),
                        math.sin(rel_yaw),
                        1.0 if b_name in self._hider_ids else 0.0,
                        1.0 if b_name in self._seeker_ids else 0.0,
                        1.0 if b_name in self.blueprint.box_body_names else 0.0,
                        1.0 if b_name in self.blueprint.ramp_body_names else 0.0,
                        1.0 if b_name in self.locked_bodies else 0.0,
                    ],
                    dtype=np.float32,
                )
                candidates.append((dist_xy, feat))
            candidates.sort(key=lambda item: item[0])
            for idx, (_d, feat) in enumerate(candidates[:max_ent]):
                entities[idx] = feat
                entity_mask[idx] = 1.0

        return AgentObservation(vector=vec, entities=entities, entity_mask=entity_mask)

    def _build_all_observations(self, record_rays: bool = False) -> Dict[str, AgentObservation]:
        return {aid: self._build_agent_obs(aid, record_rays=False) for aid in self._all_ids}

    def get_global_state(self) -> Optional[Dict[str, np.ndarray]]:
        if self.blueprint is None or self.data is None:
            return None
        half = self.blueprint.half_size
        wall_h = max(1.0, self.blueprint.wall_height)
        prep_steps = int(self.config.get("prep_phase_steps", 24))
        max_steps = max(1, int(self.config.get("max_steps", 140)))
        parts: List[float] = [
            1.0 if self.step_count < prep_steps else 0.0,
            float(self.step_count) / max_steps,
            float(len(self._seen_hiders)) / max(1, len(self._hider_ids)),
            float(len(self.locked_bodies)) / max(1, len(self.blueprint.movable_body_names)),
        ]
        for aid in self._all_ids:
            pos, quat = self._get_body_pos_quat(aid)
            lin, _ = self._get_body_vel(aid)
            yaw = quat_to_yaw(quat)
            parts.extend(
                [
                    float(pos[0]) / half, float(pos[1]) / half, float(pos[2]) / wall_h,
                    float(lin[0]) / 5.0, float(lin[1]) / 5.0, math.cos(yaw), math.sin(yaw),
                ]
            )
        for b_name in self.blueprint.movable_body_names:
            pos, quat = self._get_body_pos_quat(b_name)
            yaw = quat_to_yaw(quat)
            parts.extend(
                [
                    float(pos[0]) / half, float(pos[1]) / half, float(pos[2]) / wall_h,
                    math.cos(yaw), math.sin(yaw), 1.0 if b_name in self.locked_bodies else 0.0,
                ]
            )
        arr = np.asarray(parts, dtype=np.float32)
        expected = self._global_state_dim()
        if arr.size < expected:
            padded = np.zeros(expected, dtype=np.float32)
            padded[: arr.size] = arr
            arr = padded
        return {"global_state": arr[:expected]}

    def build_render_frame(self, include_rays: bool = True, detail_level: str = "full") -> RenderFrame:
        assert self.model is not None and self.data is not None and self.blueprint is not None
        prep_steps = int(self.config.get("prep_phase_steps", 24))
        phase = "PREP PHASE" if self.step_count < prep_steps else "HUNT PHASE"
        overrides: Dict[str, Tuple[float, float, float, float]] = {}
        for h_id in self._seen_hiders:
            overrides[f"{h_id}_body"] = (1.0, 0.86, 0.22, 1.0)
        geoms = extract_render_geoms(
            self.model, self.data, geom_meta=self.blueprint.geom_meta,
            locked_bodies=self.locked_bodies, rgba_overrides=overrides,
        )
        constraints: List[RenderConstraint] = []
        for aid, target_body in self.grab_map.items():
            a_pos, _ = self._get_body_pos_quat(aid)
            b_pos, _ = self._get_body_pos_quat(target_body)
            constraints.append(
                RenderConstraint(
                    label=f"grab_{aid}",
                    start=(float(a_pos[0]), float(a_pos[1]), float(a_pos[2] + 0.15)),
                    end=(float(b_pos[0]), float(b_pos[1]), float(b_pos[2] + 0.25)),
                    color=(0.3, 0.95, 0.88, 0.9),
                    active=True,
                )
            )
        for s_id, h_id in self._last_sight_links:
            s_pos, _ = self._get_body_pos_quat(s_id)
            h_pos, _ = self._get_body_pos_quat(h_id)
            constraints.append(
                RenderConstraint(
                    label=f"los_{s_id}_{h_id}",
                    start=(float(s_pos[0]), float(s_pos[1]), float(s_pos[2] + 0.28)),
                    end=(float(h_pos[0]), float(h_pos[1]), float(h_pos[2] + 0.25)),
                    color=(1.0, 0.22, 0.28, 0.95),
                    active=True,
                )
            )
        hud = [
            {
                "agent_id": aid,
                "team": self._descriptors[aid].team_id,
                "role": self._descriptors[aid].role,
                "reward": round(self._agent_cum_rewards.get(aid, 0.0), 2),
                "seen": aid in self._seen_hiders,
                "grabbing": self.grab_map.get(aid),
                "height": round(float(self._get_body_pos_quat(aid)[0][2]), 2),
            }
            for aid in self._all_ids
        ]
        return RenderFrame(
            env_id=self.env_id,
            env_name=self.ENV_NAME,
            category=self.CATEGORY,
            episode=self.episode_count,
            step=self.step_count,
            max_steps=int(self.config["max_steps"]),
            sim_time=self.sim_time,
            phase=phase,
            geoms=geoms,
            rays=self._compute_visual_rays_only() if include_rays else [],
            constraints=constraints,
            agents_hud=hud,
            events=list(self._last_events[-6:]),
            camera_hint={
                "position": [0.0, -self.blueprint.half_size * 1.45, self.blueprint.half_size * 1.15],
                "target": [0.0, 0.0, 0.8],
                "arena_size": self.blueprint.half_size * 2.0,
            },
        )

    def get_state_snapshot(self) -> Dict[str, Any]:
        assert self.data is not None and self.blueprint is not None
        snap = super().get_state_snapshot()
        snap.update(
            {
                "xml_string": self.blueprint.xml_string,
                "qpos": self.data.qpos.copy(),
                "qvel": self.data.qvel.copy(),
                "locked_bodies": list(self.locked_bodies),
                "locked_poses": {k: (v[0].copy(), v[1].copy()) for k, v in self.locked_poses.items()},
                "grab_map": dict(self.grab_map),
                "hider_seen_frames": self._hider_seen_frames,
                "hider_hidden_frames": self._hider_hidden_frames,
            }
        )
        return snap

    def load_state_snapshot(self, snapshot: Dict[str, Any]) -> None:
        super().load_state_snapshot(snapshot)
        if "qpos" in snapshot and self.data is not None and self.model is not None:
            qp = np.asarray(snapshot["qpos"], dtype=np.float64)
            qv = np.asarray(snapshot["qvel"], dtype=np.float64)
            if qp.shape == self.data.qpos.shape and qv.shape == self.data.qvel.shape:
                self.data.qpos[:] = qp
                self.data.qvel[:] = qv
                mujoco.mj_forward(self.model, self.data)
        self.locked_bodies = set(snapshot.get("locked_bodies", []))
        self.locked_poses = dict(snapshot.get("locked_poses", {}))
        self.grab_map = dict(snapshot.get("grab_map", {}))
        self._hider_seen_frames = int(snapshot.get("hider_seen_frames", 0))
        self._hider_hidden_frames = int(snapshot.get("hider_hidden_frames", 0))

    def reconfigure(self, config_patch: Dict[str, Any]) -> None:
        merged = deep_merge_dicts(self.config, config_patch)
        self.config = HideAndSeekConfig.model_validate(merged).model_dump()
        self._sync_agent_roster()
        self._rebuild_world()

    def close(self) -> None:
        self.model = None
        self.data = None