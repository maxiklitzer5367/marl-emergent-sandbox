"""Custom Squid Game & Morphology MARL Environment (MuJoCo, Zero-Cheating)."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np

from core.config import MorphologyDNA, SquidGameConfig, deep_merge_dicts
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
from envs.mujoco_utils import (
    cast_ray_fan,
    extract_render_geoms,
    mj_name_to_id,
    quat_rotate_vec,
    quat_to_up_z,
    quat_to_yaw,
    world_to_local_2d,
)
from envs.squid_game.challenges import (
    ChallengeState,
    build_challenge_world_xml,
    get_agent_spawn_poses,
    update_challenge_step,
)
from envs.squid_game.morphology import CompiledAgentRig, compile_morphology_xml, estimate_spawn_height


def _fallback_default_morphologies() -> List[Dict[str, Any]]:
    return [
        {
            "dna_id": "biped_fallback",
            "name": "Biped Runner",
            "torso_size": (0.22, 0.16, 0.24),
            "torso_mass": 6.0,
            "color": (0.18, 0.82, 0.65, 1.0),
            "symmetry": True,
            "limbs": [
                {
                    "limb_id": "hip_l",
                    "parent_id": "torso",
                    "attach_offset": (0.0, 0.16, -0.20),
                    "length": 0.40,
                    "radius": 0.058,
                    "mass": 1.5,
                    "joint_axis": (0.0, 1.0, 0.0),
                    "joint_range": (-1.2, 1.2),
                    "max_torque": 48.0,
                    "damping": 1.5,
                    "mirror_pair": True,
                },
                {
                    "limb_id": "shin_l",
                    "parent_id": "hip_l",
                    "attach_offset": (0.0, 0.0, -0.40),
                    "length": 0.36,
                    "radius": 0.046,
                    "mass": 0.9,
                    "joint_axis": (0.0, 1.0, 0.0),
                    "joint_range": (-1.5, 0.3),
                    "max_torque": 38.0,
                    "damping": 1.2,
                    "mirror_pair": True,
                },
            ],
        }
    ]


@REGISTRY.register
class SquidGameMorphologyEnv(MARLEnvironment):
    """Articulated custom-body survival challenges: RLGL, Glass Bridge, Shrinking Arena, Sprint."""

    ENV_NAME = "squid_game"
    DISPLAY_NAME = "Squid Game & Morphology Arena"
    CATEGORY = GameCategory.MORPHOLOGY_3D
    DESCRIPTION = (
        "Each agent controls a unique articulated body DNA (2/3/4/asymmetric limbs) "
        "via raw joint torques and proprioceptive sensors across survival challenges."
    )
    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        env_id: int = 0,
    ) -> None:
        base_cfg = SquidGameConfig().model_dump()
        merged = deep_merge_dicts(base_cfg, config or {})
        validated = SquidGameConfig.model_validate(merged).model_dump()
        if not validated.get("morphologies"):
            validated["morphologies"] = _fallback_default_morphologies()
        super().__init__(config=validated, seed=seed, env_id=env_id)

        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.challenge: Optional[ChallengeState] = None
        self.rigs: Dict[str, CompiledAgentRig] = {}
        self.geom_meta: Dict[str, Dict[str, Any]] = {}

        self._agent_ids: List[str] = []
        self._morph_by_agent: Dict[str, Dict[str, Any]] = {}
        self._descriptors: Dict[str, AgentDescriptor] = {}

        self._torso_bid: Dict[str, int] = {}
        self._torso_qpos: Dict[str, int] = {}
        self._torso_qvel: Dict[str, int] = {}
        self._joint_qpos: Dict[str, List[int]] = {}
        self._joint_qvel: Dict[str, List[int]] = {}
        self._act_ids: Dict[str, List[int]] = {}

        self._alive: Set[str] = set()
        self._finished: Set[str] = set()
        self._eliminated: Set[str] = set()
        self._prev_x: Dict[str, float] = {}
        self._prev_actions: Dict[str, np.ndarray] = {}
        self._cum_rewards: Dict[str, float] = {}
        self._red_grace_counter = 0
        self._upside_down_streak: Dict[str, int] = {aid: 0 for aid in self._agent_ids}
        self._rgba_overrides: Dict[str, Tuple[float, float, float, float]] = {}
        self._last_rays: List[RenderRay] = []
        self._last_events: List[str] = []

        self._sync_morphology_roster()
        self._rebuild_world()

    def _sync_morphology_roster(self) -> None:
        num = int(self.config.get("num_agents", 4))
        pool = self.config.get("morphologies") or _fallback_default_morphologies()
        self._agent_ids = [f"agent_{i}" for i in range(num)]
        self._descriptors = {}
        new_morphs: Dict[str, Dict[str, Any]] = {}
        for i, aid in enumerate(self._agent_ids):
            if aid in self._morph_by_agent:
                dna = copy.deepcopy(self._morph_by_agent[aid])
            else:
                dna = copy.deepcopy(pool[i % len(pool)])
            new_morphs[aid] = MorphologyDNA.model_validate(dna).model_dump()
            # Each morphology slot gets its own policy_group so heterogeneous joint counts train cleanly
            self._descriptors[aid] = AgentDescriptor(
                agent_id=aid,
                team_id=aid,
                policy_group=f"morph_{i}",
                role=new_morphs[aid]["name"],
                morphology_id=new_morphs[aid]["dna_id"],
                color=tuple(float(c) for c in new_morphs[aid]["color"]),  # type: ignore[arg-type]
                metadata={"joints": MorphologyDNA.model_validate(new_morphs[aid]).count_actuated_limbs()},
            )
        self._morph_by_agent = new_morphs

    def _agent_obs_dim(self, agent_id: str) -> int:
        rig = self.rigs[agent_id]
        n_act = rig.num_actuators
        # torso(11) + joints(2*n) + prev_action(n) + challenge_cues(7) + rays(4*R)
        return 11 + 3 * n_act + 7 + 4 * int(self.config["num_rays"])

    def get_agent_descriptors(self) -> Dict[str, AgentDescriptor]:
        return dict(self._descriptors)

    def get_obs_spec(self, agent_id: str) -> ObservationSpec:
        return ObservationSpec(
            vector_dim=self._agent_obs_dim(agent_id),
            sensor_tags=(
                "torso_orientation_up_gravity",
                "torso_linear_angular_vel",
                "joint_angles_velocities",
                "previous_motor_torques",
                "challenge_visual_cues",
                "raycast_lidar_4ch",
            ),
            zero_cheating_verified=True,
        )

    def get_action_spec(self, agent_id: str) -> ActionSpec:
        n_act = max(1, self.rigs[agent_id].num_actuators)
        return ActionSpec(
            space_type=SpaceType.BOX,
            continuous_dim=n_act,
            low=np.full(n_act, -1.0, dtype=np.float32),
            high=np.full(n_act, 1.0, dtype=np.float32),
        )

    def get_global_state_spec(self) -> Optional[ObservationSpec]:
        dim = 4 + len(self._agent_ids) * 6
        return ObservationSpec(
            vector_dim=dim,
            sensor_tags=("ctde_critic_arena_state",),
            zero_cheating_verified=True,
        )

    def get_morphologies(self) -> Dict[str, Dict[str, Any]]:
        return copy.deepcopy(self._morph_by_agent)

    def set_morphology(self, agent_id: str, dna: Dict[str, Any]) -> None:
        if agent_id not in self._agent_ids:
            raise KeyError(f"Unknown agent_id '{agent_id}'. Available: {self._agent_ids}")
        validated = MorphologyDNA.model_validate(dna).model_dump()
        self._morph_by_agent[agent_id] = validated
        idx = self._agent_ids.index(agent_id)
        self._descriptors[agent_id] = AgentDescriptor(
            agent_id=agent_id,
            team_id=agent_id,
            policy_group=f"morph_{idx}",
            role=validated["name"],
            morphology_id=validated["dna_id"],
            color=tuple(float(c) for c in validated["color"]),  # type: ignore[arg-type]
            metadata={"joints": MorphologyDNA.model_validate(validated).count_actuated_limbs()},
        )
        self._rebuild_world()

    def _rebuild_world(self) -> None:
        world_xml, challenge = build_challenge_world_xml(self.config, self.rng)
        self.challenge = challenge
        self.geom_meta = dict(challenge.geom_meta)

        heights = [
            estimate_spawn_height(MorphologyDNA.model_validate(self._morph_by_agent[aid]))
            for aid in self._agent_ids
        ]
        spawn_poses = get_agent_spawn_poses(challenge, len(self._agent_ids), heights)

        agent_xml_parts: List[str] = []
        act_xml_parts: List[str] = []
        self.rigs = {}
        for idx, aid in enumerate(self._agent_ids):
            pos_xyz, yaw = spawn_poses[idx]
            b_xml, a_xml, rig = compile_morphology_xml(aid, self._morph_by_agent[aid], pos_xyz, yaw_rad=yaw)
            agent_xml_parts.append(b_xml)
            act_xml_parts.append(a_xml)
            self.rigs[aid] = rig
            self.geom_meta.update(rig.geom_meta)

        dt = float(self.config.get("physics_timestep", 0.01))
        xml = "\n".join(
            [
                '<mujoco model="squid_morphology_arena">',
                '  <compiler angle="radian" coordinate="local"/>',
                f'  <option timestep="{dt}" gravity="0 0 -9.81" iterations="30" solver="PGS"/>',
                "  <asset>",
                '    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256" rgb1="0.15 0.18 0.24" rgb2="0.21 0.25 0.33"/>',
                '    <material name="floor_mat" texture="grid_tex" texrepeat="16 16" reflectance="0.06"/>',
                "  </asset>",
                "  <worldbody>",
                '    <light name="key" pos="6 -8 16" dir="-0.2 0.3 -1" diffuse="0.92 0.94 1.0"/>',
                '    <light name="rim" pos="-4 12 12" dir="0.2 -0.4 -1" diffuse="0.38 0.48 0.62"/>',
                world_xml,
                "\n".join(agent_xml_parts),
                "  </worldbody>",
                "  <actuator>",
                "\n".join(act_xml_parts),
                "  </actuator>",
                "</mujoco>",
            ]
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._cache_indices()

        self._alive = set(self._agent_ids)
        self._finished.clear()
        self._eliminated.clear()
        self._prev_actions = {aid: np.zeros(self.rigs[aid].num_actuators, dtype=np.float32) for aid in self._agent_ids}
        self._cum_rewards = {aid: 0.0 for aid in self._agent_ids}
        self._red_grace_counter = 0
        self._upside_down_streak: Dict[str, int] = {aid: 0 for aid in self._agent_ids}
        self._rgba_overrides = {}

        mujoco.mj_forward(self.model, self.data)
        self._prev_x = {aid: float(self.data.qpos[self._torso_qpos[aid]]) for aid in self._agent_ids}

    def _cache_indices(self) -> None:
        assert self.model is not None
        self._torso_bid.clear()
        self._torso_qpos.clear()
        self._torso_qvel.clear()
        self._joint_qpos.clear()
        self._joint_qvel.clear()
        self._act_ids.clear()

        for aid, rig in self.rigs.items():
            bid = mj_name_to_id(self.model, mujoco.mjtObj.mjOBJ_BODY, rig.torso_body_name)
            fid = mj_name_to_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, rig.freejoint_name)
            self._torso_bid[aid] = bid
            self._torso_qpos[aid] = int(self.model.jnt_qposadr[fid])
            self._torso_qvel[aid] = int(self.model.jnt_dofadr[fid])

            jq, jv, acts = [], [], []
            for jn in rig.joint_names:
                jid = mj_name_to_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                jq.append(int(self.model.jnt_qposadr[jid]))
                jv.append(int(self.model.jnt_dofadr[jid]))
            for an in rig.actuator_names:
                acts.append(mj_name_to_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an))
            self._joint_qpos[aid] = jq
            self._joint_qvel[aid] = jv
            self._act_ids[aid] = acts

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
        self._rebuild_world()
        assert self.challenge is not None
        self._last_events = [f"Ep {self.episode_count}: {self.challenge.mode}"]
        self._last_rays = []

        obs = self._build_all_obs(record_rays=False)
        infos = {
            aid: {
                "is_turn": True,
                "alive": True,
                "morphology": self._morph_by_agent[aid]["name"],
            }
            for aid in self._agent_ids
        }
        return obs, infos

    def _torso_state(self, aid: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.data is not None
        qa = self._torso_qpos[aid]
        va = self._torso_qvel[aid]
        pos = self.data.qpos[qa : qa + 3].copy()
        quat = self.data.qpos[qa + 3 : qa + 7].copy()
        lin = self.data.qvel[va : va + 3].copy()
        ang = self.data.qvel[va + 3 : va + 6].copy()
        return pos, quat, lin, ang

    def step(self, actions: Dict[str, Any]) -> StepResult:
        assert self.model is not None and self.data is not None and self.challenge is not None
        frame_skip = int(self.config.get("frame_skip", 4))
        max_steps = int(self.config.get("max_steps", 360))
        act_scale = float(self.config.get("action_scale", 1.0))
        rew_cfg = self.config["rewards"]

        prev_light = self.challenge.light_state

        # Apply actuator torque commands
        scaled_actions: Dict[str, np.ndarray] = {}
        for aid in self._agent_ids:
            n_act = self.rigs[aid].num_actuators
            raw = np.asarray(actions.get(aid, np.zeros(n_act)), dtype=np.float32).reshape(-1)
            if raw.size < n_act:
                pad = np.zeros(n_act, dtype=np.float32)
                pad[: raw.size] = raw
                raw = pad
            act = np.clip(raw[:n_act], -1.0, 1.0)
            scaled_actions[aid] = act
            if aid in self._alive:
                for act_id, val in zip(self._act_ids[aid], act):
                    if act_id >= 0:
                        self.data.ctrl[act_id] = float(val * act_scale)
            else:
                for act_id in self._act_ids[aid]:
                    if act_id >= 0:
                        self.data.ctrl[act_id] = 0.0

        for _ in range(frame_skip):
            mujoco.mj_step(self.model, self.data)
            if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
                np.nan_to_num(self.data.qpos, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                np.nan_to_num(self.data.qvel, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(self.data.qvel, -22.0, 22.0, out=self.data.qvel)

        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        self.sim_time += frame_skip * float(self.model.opt.timestep)

        positions: Dict[str, Tuple[float, float, float]] = {}
        for aid in self._agent_ids:
            p, _, _, _ = self._torso_state(aid)
            positions[aid] = (float(p[0]), float(p[1]), float(p[2]))

        ch_overrides, ch_events = update_challenge_step(
            state=self.challenge,
            step_idx=self.step_count,
            max_steps=max_steps,
            cfg=self.config,
            model=self.model,
            data=self.data,
            agent_positions={a: positions[a] for a in self._alive},
            rng=self.rng,
        )
        self._rgba_overrides = dict(ch_overrides)
        self._last_events.extend(ch_events)
        if len(self._last_events) > 20:
            self._last_events = self._last_events[-20:]

        if self.challenge.light_state == "RED":
            if prev_light != "RED":
                self._red_grace_counter = 3
            elif self._red_grace_counter > 0:
                self._red_grace_counter -= 1
        else:
            self._red_grace_counter = 0
        self._upside_down_streak: Dict[str, int] = {aid: 0 for aid in self._agent_ids}

        rewards: Dict[str, float] = {}
        terminated: Dict[str, bool] = {}
        truncated: Dict[str, bool] = {}

        mode = self.challenge.mode
        for aid in self._agent_ids:
            if aid not in self._alive:
                rewards[aid] = 0.0
                terminated[aid] = True
                truncated[aid] = False
                continue

            pos, quat, lin, _ang = self._torso_state(aid)
            up_z = quat_to_up_z(quat)
            act = scaled_actions[aid]
            energy = float(np.mean(act * act)) if act.size > 0 else 0.0

            prev_act = self._prev_actions.get(aid, act)
            smooth_pen = float(np.mean((act - prev_act) ** 2)) if act.size > 0 else 0.0
            surv_key = "arena_survival_per_step" if mode == "shrinking_arena" else "survival_per_step"
            r = float(rew_cfg.get(surv_key, 0.005))
            r += float(rew_cfg.get("energy_penalty", -0.008)) * energy
            r += float(rew_cfg.get("smoothness_penalty", -0.006)) * smooth_pen
            if up_z > 0.35:
                r += float(rew_cfg.get("upright_bonus", 0.015)) * up_z
                self._upside_down_streak[aid] = 0
            elif up_z < -0.25 and mode != "shrinking_arena":
                self._upside_down_streak[aid] = self._upside_down_streak.get(aid, 0) + 1
            else:
                self._upside_down_streak[aid] = 0

            eliminated_now = False
            finished_now = False

            if mode == "shrinking_arena":
                dist_center = math.hypot(float(pos[0]), float(pos[1]))
                if dist_center > self.challenge.safe_radius or pos[2] < -0.8:
                    eliminated_now = True
                else:
                    # Pure goal incentive: staying near center/alive safely
                    r += float(rew_cfg.get("progress_weight", 1.5)) * 0.02 * (
                        1.0 - dist_center / max(1.0, self.challenge.safe_radius)
                    )
            else:
                dx = float(pos[0]) - self._prev_x.get(aid, float(pos[0]))
                self._prev_x[aid] = float(pos[0])
                r += float(rew_cfg.get("progress_weight", 1.5)) * float(np.clip(dx, -1.0, 1.0))

                if mode == "red_light_green_light":
                    horiz_speed = math.hypot(float(lin[0]), float(lin[1]))
                    if self.challenge.light_state == "GREEN" and horiz_speed < 0.16:
                        r += float(rew_cfg.get("green_idle_penalty", -0.025))
                    elif self.challenge.light_state == "RED" and self._red_grace_counter == 0:
                        if horiz_speed > 0.42:
                            r += float(rew_cfg.get("red_light_move_penalty", -4.0))
                            eliminated_now = True
                        else:
                            r += float(rew_cfg.get("red_light_hold_bonus", 0.07))
                if self._upside_down_streak.get(aid, 0) >= 18:
                    r -= 2.0
                    eliminated_now = True

                if pos[2] < -1.1:
                    eliminated_now = True
                elif pos[0] >= self.challenge.finish_x:
                    finished_now = True

            if finished_now:
                r += float(rew_cfg.get("finish_bonus", 15.0))
                self._alive.discard(aid)
                self._finished.add(aid)
                self._last_events.append(f"{self._morph_by_agent[aid]['name']} FINISHED!")
                terminated[aid] = True
            elif eliminated_now:
                r += float(rew_cfg.get("elimination_penalty", -8.0))
                self._alive.discard(aid)
                self._eliminated.add(aid)
                self._last_events.append(f"{self._morph_by_agent[aid]['name']} eliminated")
                terminated[aid] = True
            else:
                terminated[aid] = False

            self._prev_actions[aid] = act.copy()
            rewards[aid] = r
            self._cum_rewards[aid] = self._cum_rewards.get(aid, 0.0) + r
            truncated[aid] = False

        # Visual dim for eliminated bodies
        for eid in self._eliminated:
            self._rgba_overrides[f"{eid}_torso_g"] = (0.35, 0.14, 0.18, 0.55)
        for fid in self._finished:
            self._rgba_overrides[f"{fid}_torso_g"] = (0.20, 0.98, 0.58, 1.0)

        time_up = self.step_count >= max_steps
        all_done = (len(self._alive) == 0) or time_up or (
            mode == "shrinking_arena" and len(self._agent_ids) >= 2 and len(self._alive) <= 1
        )

        if time_up:
            for aid in self._alive:
                truncated[aid] = True

        winner_team: Optional[str] = None
        if all_done:
            if self._finished:
                winner_team = max(self._finished, key=lambda a: self._cum_rewards.get(a, -1e9))
            elif self._alive:
                winner_team = max(self._alive, key=lambda a: self._cum_rewards.get(a, -1e9))
            else:
                winner_team = max(self._agent_ids, key=lambda a: self._cum_rewards.get(a, -1e9))

        obs = self._build_all_obs(record_rays=False)
        infos = {
            aid: {
                "is_turn": aid in self._alive,
                "alive": aid in self._alive,
                "finished": aid in self._finished,
                "eliminated": aid in self._eliminated,
                "morphology": self._morph_by_agent[aid]["name"],
            }
            for aid in self._agent_ids
        }
        g_payload = self.get_global_state()
        return StepResult(
            observations=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            infos=infos,
            global_state=g_payload["global_state"] if g_payload else None,
            episode_done=all_done,
            episode_metrics={
                "winner_team": winner_team,
                "challenge_mode": mode,
                "survivors": len(self._alive) + len(self._finished),
                "finishers": len(self._finished),
                "eliminated": len(self._eliminated),
                "light_state": self.challenge.light_state,
            },
        )

    def _build_agent_obs(self, aid: str, record_rays: bool = False) -> Tuple[AgentObservation, List[RenderRay]]:
        assert self.model is not None and self.data is not None and self.challenge is not None
        rig = self.rigs[aid]
        pos, quat, lin, ang = self._torso_state(aid)
        yaw = quat_to_yaw(quat)
        up_z = quat_to_up_z(quat)
        inv_quat = np.array([quat[0], -quat[1], -quat[2], -quat[3]], dtype=np.float64)
        grav_local = quat_rotate_vec(inv_quat, (0.0, 0.0, -1.0))
        l_vx, l_vy = world_to_local_2d((0.0, 0.0), yaw, (lin[0], lin[1]))

        torso_feats = np.array(
            [
                float(pos[2]) / 2.0,
                up_z,
                float(grav_local[0]),
                float(grav_local[1]),
                float(grav_local[2]),
                float(l_vx) / 5.0,
                float(l_vy) / 5.0,
                float(lin[2]) / 5.0,
                float(ang[0]) / 6.0,
                float(ang[1]) / 6.0,
                float(ang[2]) / 6.0,
            ],
            dtype=np.float32,
        )

        # Joint angles normalized to [-1, 1] + velocities
        j_pos_norm = []
        j_vel_norm = []
        for idx, (qadr, vadr) in enumerate(zip(self._joint_qpos[aid], self._joint_qvel[aid])):
            lo, hi = rig.joint_ranges[idx]
            mid = 0.5 * (hi + lo)
            half = max(0.05, 0.5 * (hi - lo))
            j_pos_norm.append(float((self.data.qpos[qadr] - mid) / half))
            j_vel_norm.append(float(np.clip(self.data.qvel[vadr] / 12.0, -2.0, 2.0)))

        prev_act = self._prev_actions.get(aid, np.zeros(rig.num_actuators, dtype=np.float32))

        max_steps = max(1, int(self.config.get("max_steps", 360)))
        cues = np.array(
            [
                1.0 if self.challenge.light_state == "GREEN" else 0.0,
                1.0 if self.challenge.light_state == "WARN" else 0.0,
                1.0 if self.challenge.light_state == "RED" else 0.0,
                float(self.challenge.finish_x - pos[0]) / max(1.0, self.challenge.arena_length),
                float(pos[1]) / max(1.0, self.challenge.arena_width * 0.5),
                float(self.challenge.safe_radius) / max(1.0, self.challenge.arena_width),
                float(max_steps - self.step_count) / max_steps,
            ],
            dtype=np.float32,
        )

        ray_feats, rays = cast_ray_fan(
            self.model,
            self.data,
            agent_id=aid,
            origin=pos + np.array([0.0, 0.0, 0.05], dtype=np.float64),
            yaw=yaw,
            num_rays=int(self.config["num_rays"]),
            max_dist=float(self.config["ray_max_dist"]),
            fov_rad=math.radians(180.0),
            body_exclude=self._torso_bid[aid],
            geom_meta=self.geom_meta,
            record_visual=(record_rays and aid in self._alive),
        )

        vec = np.concatenate(
            [
                torso_feats,
                np.asarray(j_pos_norm, dtype=np.float32),
                np.asarray(j_vel_norm, dtype=np.float32),
                prev_act.astype(np.float32),
                cues,
                ray_feats,
            ],
            axis=0,
        ).astype(np.float32)
        return AgentObservation(vector=vec), rays


    def _compute_visual_rays_only(self) -> List[RenderRay]:
        assert self.model is not None and self.data is not None
        out: List[RenderRay] = []
        for aid in self._alive:
            pos, quat, _, _ = self._torso_state(aid)
            _, r_list = cast_ray_fan(
                self.model, self.data, agent_id=aid,
                origin=pos + np.array([0.0, 0.0, 0.05], dtype=np.float64),
                yaw=quat_to_yaw(quat), num_rays=int(self.config["num_rays"]),
                max_dist=float(self.config["ray_max_dist"]), fov_rad=math.radians(180.0),
                body_exclude=self._torso_bid[aid], geom_meta=self.geom_meta, record_visual=True,
            )
            out.extend(r_list)
        return out

    def _build_all_obs(self, record_rays: bool = False) -> Dict[str, AgentObservation]:
        obs: Dict[str, AgentObservation] = {}
        all_rays: List[RenderRay] = []
        for aid in self._agent_ids:
            o, r = self._build_agent_obs(aid, record_rays=record_rays)
            obs[aid] = o
            if record_rays:
                all_rays.extend(r)
        if record_rays:
            self._last_rays = all_rays
        return obs

    def get_global_state(self) -> Optional[Dict[str, np.ndarray]]:
        if self.challenge is None or self.data is None:
            return None
        max_steps = max(1, int(self.config.get("max_steps", 360)))
        parts: List[float] = [
            float(self.step_count) / max_steps,
            1.0 if self.challenge.light_state == "GREEN" else 0.0,
            1.0 if self.challenge.light_state == "RED" else 0.0,
            float(self.challenge.safe_radius) / max(1.0, self.challenge.arena_width),
        ]
        for aid in self._agent_ids:
            pos, quat, lin, _ = self._torso_state(aid)
            parts.extend(
                [
                    float(pos[0]) / max(1.0, self.challenge.arena_length),
                    float(pos[1]) / max(1.0, self.challenge.arena_width),
                    float(pos[2]) / 2.0,
                    quat_to_up_z(quat),
                    float(lin[0]) / 5.0,
                    1.0 if aid in self._alive else 0.0,
                ]
            )
        return {"global_state": np.asarray(parts, dtype=np.float32)}

    def build_render_frame(
        self,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        assert self.model is not None and self.data is not None and self.challenge is not None
        geoms = extract_render_geoms(
            self.model,
            self.data,
            geom_meta=self.geom_meta,
            rgba_overrides=self._rgba_overrides,
        )
        hud: List[Dict[str, Any]] = []
        for aid in self._agent_ids:
            pos, quat, _, _ = self._torso_state(aid)
            status = "ALIVE" if aid in self._alive else ("FINISHED" if aid in self._finished else "ELIMINATED")
            prog = (
                float(np.clip(pos[0] / max(1.0, self.challenge.finish_x), 0.0, 1.0)) * 100.0
                if self.challenge.mode != "shrinking_arena"
                else float(
                    np.clip(
                        1.0 - math.hypot(pos[0], pos[1]) / max(1.0, self.challenge.safe_radius), 0.0, 1.0
                    )
                )
                * 100.0
            )
            hud.append(
                {
                    "agent_id": aid,
                    "morphology": self._morph_by_agent[aid]["name"],
                    "joints": self.rigs[aid].num_actuators,
                    "status": status,
                    "progress_pct": round(prog, 1),
                    "upright": round(quat_to_up_z(quat), 2),
                    "reward": round(self._cum_rewards.get(aid, 0.0), 2),
                }
            )

        phase_label = self.challenge.mode.upper()
        if self.challenge.mode == "red_light_green_light":
            phase_label = f"RLGL · {self.challenge.light_state}"

        cam_x = 0.0 if self.challenge.mode == "shrinking_arena" else self.challenge.arena_length * 0.42
        cam_dist = 14.0 if self.challenge.mode == "shrinking_arena" else 16.0
        constraints: List[RenderConstraint] = []
        if self.challenge.mode != "shrinking_arena":
            constraints.append(
                RenderConstraint(
                    label="finish_gate",
                    start=(self.challenge.finish_x, -self.challenge.arena_width * 0.5, 2.2),
                    end=(self.challenge.finish_x, self.challenge.arena_width * 0.5, 2.2),
                    color=(0.18, 0.96, 0.56, 0.85),
                    active=True,
                )
            )

        return RenderFrame(
            env_id=self.env_id,
            env_name=self.ENV_NAME,
            category=self.CATEGORY,
            episode=self.episode_count,
            step=self.step_count,
            max_steps=int(self.config["max_steps"]),
            sim_time=self.sim_time,
            phase=phase_label,
            geoms=geoms,
            rays=self._compute_visual_rays_only() if include_rays else [],
            constraints=constraints,
            agents_hud=hud,
            events=list(self._last_events[-8:]),
            camera_hint={
                "position": [cam_x - 3.0, -cam_dist, 9.5],
                "target": [cam_x, 0.0, 0.8],
                "arena_size": max(self.challenge.arena_length, self.challenge.arena_width),
            },
        )

    def reconfigure(self, config_patch: Dict[str, Any]) -> None:
        merged = deep_merge_dicts(self.config, config_patch)
        self.config = SquidGameConfig.model_validate(merged).model_dump()
        if "morphologies" in config_patch:
            self._morph_by_agent.clear()
        self._sync_morphology_roster()
        self._rebuild_world()

    def close(self) -> None:
        self.model = None
        self.data = None