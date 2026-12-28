"""Pydantic v2 configuration schemas, deep merge, validation and live reload."""

from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.storage import atomic_write_json, read_json


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1024, le=65535)
    ws_send_timeout_sec: float = Field(default=0.4, ge=0.05, le=5.0)
    ws_max_queue: int = Field(default=2, ge=1, le=32)
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_dir: str = "data"
    checkpoints_dir: str = "data/checkpoints"
    exports_dir: str = "data/exports"
    logs_dir: str = "data/logs"
    db_path: str = "data/marl_sandbox.db"
    sqlite_busy_timeout_ms: int = Field(default=10000, ge=1000, le=60000)


class PPOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    learning_rate: float = Field(default=3e-4, gt=0.0, le=1e-1)
    lr_final_ratio: float = Field(default=0.1, ge=0.01, le=1.0)
    lr_decay_total_steps: int = Field(default=5_000_000, ge=10_000)
    gamma: float = Field(default=0.995, ge=0.8, le=0.9999)
    gae_lambda: float = Field(default=0.95, ge=0.5, le=1.0)
    clip_eps: float = Field(default=0.2, ge=0.05, le=0.5)
    value_clip_eps: float = Field(default=0.2, ge=0.05, le=1.0)
    entropy_coef_start: float = Field(default=0.015, ge=0.0, le=0.5)
    entropy_coef_end: float = Field(default=0.002, ge=0.0, le=0.5)
    entropy_decay_steps: int = Field(default=3_000_000, ge=1_000)
    value_loss_coef: float = Field(default=0.5, ge=0.05, le=5.0)
    max_grad_norm: float = Field(default=0.5, ge=0.05, le=10.0)
    target_kl: float = Field(default=0.025, ge=0.001, le=0.5)
    rollout_steps: int = Field(default=256, ge=16, le=4096)
    num_epochs: int = Field(default=6, ge=1, le=30)
    num_minibatches: int = Field(default=4, ge=1, le=64)
    normalize_advantages: bool = True
    use_value_clipping: bool = True
    use_obs_normalization: bool = True
    use_reward_normalization: bool = False
    hidden_dim: int = Field(default=256, ge=32, le=1024)
    entity_embed_dim: int = Field(default=128, ge=32, le=512)
    num_attention_heads: int = Field(default=4, ge=1, le=16)
    num_attention_layers: int = Field(default=2, ge=1, le=6)
    use_entity_attention: bool = True
    log_std_init: float = Field(default=-0.5, ge=-4.0, le=1.0)
    log_std_min: float = Field(default=-4.0, ge=-7.0, le=0.0)
    log_std_max: float = Field(default=1.0, ge=-2.0, le=2.0)

    @model_validator(mode="after")
    def check_attention_divisible(self) -> "PPOConfig":
        if self.entity_embed_dim % self.num_attention_heads != 0:
            raise ValueError("entity_embed_dim must be divisible by num_attention_heads")
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be smaller than log_std_max")
        return self


class EloConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    initial_rating: float = Field(default=1200.0, ge=100.0, le=3000.0)
    k_factor: float = Field(default=24.0, ge=1.0, le=128.0)
    min_rating: float = Field(default=100.0, ge=0.0, le=1000.0)
    hall_of_fame_size: int = Field(default=12, ge=1, le=100)
    league_snapshot_interval_episodes: int = Field(default=40, ge=5, le=5000)
    self_play_latest_prob: float = Field(default=0.65, ge=0.0, le=1.0)
    self_play_hof_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    self_play_random_prob: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_probs(self) -> "EloConfig":
        total = self.self_play_latest_prob + self.self_play_hof_prob + self.self_play_random_prob
        if total <= 0.0:
            raise ValueError("Self-play probabilities must sum to a positive value")
        return self


class EvolutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    population_size: int = Field(default=8, ge=2, le=64)
    eval_episodes_per_gen: int = Field(default=10, ge=1, le=200)
    elitism_count: int = Field(default=2, ge=1, le=16)
    mutation_sigma: float = Field(default=0.08, ge=0.001, le=1.0)
    morphology_mutation_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    hyperparam_perturb_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    generation_interval_episodes: int = Field(default=80, ge=10, le=5000)


class GlobalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_name: str = "MARL Emergent Sandbox"
    version: str = "1.0.0"
    active_env: str = "hide_and_seek"
    seed: int = Field(default=42, ge=0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=4, ge=1, le=64)
    deterministic_torch: bool = False
    autosave_interval_sec: float = Field(default=120.0, ge=10.0, le=3600.0)
    metrics_flush_interval_sec: float = Field(default=5.0, ge=0.5, le=60.0)
    max_auto_checkpoints: int = Field(default=12, ge=2, le=200)
    broadcast_fps: int = Field(default=30, ge=5, le=60)
    server: ServerConfig = Field(default_factory=ServerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    elo: EloConfig = Field(default_factory=EloConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)


class LimbSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limb_id: str = Field(min_length=1, max_length=40)
    parent_id: str = "torso"
    attach_offset: Tuple[float, float, float] = (0.0, 0.15, -0.1)
    length: float = Field(default=0.35, ge=0.12, le=1.2)
    radius: float = Field(default=0.05, ge=0.02, le=0.18)
    mass: float = Field(default=1.0, ge=0.15, le=10.0)
    joint_axis: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    joint_range: Tuple[float, float] = (-1.2, 1.2)
    max_torque: float = Field(default=40.0, ge=5.0, le=180.0)
    damping: float = Field(default=1.2, ge=0.1, le=20.0)
    mirror_pair: bool = False

    @model_validator(mode="after")
    def validate_limb(self) -> "LimbSpec":
        ax_norm = sum(v * v for v in self.joint_axis) ** 0.5
        if ax_norm < 1e-6:
            raise ValueError(f"Limb '{self.limb_id}' has zero-length joint_axis")
        if self.joint_range[0] >= self.joint_range[1]:
            raise ValueError(f"Limb '{self.limb_id}' joint_range min must be < max")
        return self


class MorphologyDNA(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dna_id: str = Field(min_length=1, max_length=48)
    name: str = Field(min_length=1, max_length=64)
    torso_size: Tuple[float, float, float] = (0.25, 0.18, 0.20)
    torso_mass: float = Field(default=6.0, ge=1.0, le=30.0)
    color: Tuple[float, float, float, float] = (0.2, 0.8, 0.65, 1.0)
    symmetry: bool = True
    limbs: List[LimbSpec] = Field(min_length=1, max_length=16)

    @field_validator("torso_size")
    @classmethod
    def check_torso_size(cls, value: Tuple[float, float, float]) -> Tuple[float, float, float]:
        for dim in value:
            if dim < 0.08 or dim > 0.9:
                raise ValueError("torso_size dimensions must be between 0.08 and 0.9 meters")
        return value

    @model_validator(mode="after")
    def check_limb_tree_acyclic(self) -> "MorphologyDNA":
        ids = [l.limb_id for l in self.limbs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate limb_id found in morphology '{self.dna_id}'")
        parent_map = {l.limb_id: l.parent_id for l in self.limbs}
        for limb_id in ids:
            visited = set()
            cur = limb_id
            while cur != "torso":
                if cur in visited:
                    raise ValueError(f"Cyclic limb hierarchy detected at '{limb_id}'")
                visited.add(cur)
                if cur not in parent_map:
                    raise ValueError(f"Limb '{limb_id}' references unknown parent '{cur}'")
                cur = parent_map[cur]
        return self

    def count_actuated_limbs(self) -> int:
        count = 0
        for limb in self.limbs:
            count += 2 if (self.symmetry and limb.mirror_pair and abs(limb.attach_offset[1]) > 1e-4) else 1
        return count


class HideAndSeekConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    env_name: str = "hide_and_seek"
    scenario_name: str = "Standard Arena 2v2"
    arena_mode: Literal["prefab", "procedural"] = "procedural"
    room_preset: Literal["open_court", "quad_rooms", "maze_cross", "fortress"] = "quad_rooms"
    arena_size: float = Field(default=14.0, ge=8.0, le=30.0)
    wall_height: float = Field(default=2.4, ge=1.2, le=5.0)
    num_seekers: int = Field(default=2, ge=1, le=6)
    num_hiders: int = Field(default=2, ge=1, le=6)
    num_boxes: int = Field(default=4, ge=0, le=12)
    num_elongated_boxes: int = Field(default=2, ge=0, le=6)
    num_ramps: int = Field(default=2, ge=0, le=6)
    allow_grab: bool = True
    allow_lock: bool = True
    prep_phase_steps: int = Field(default=45, ge=0, le=150)
    max_steps: int = Field(default=240, ge=40, le=1200)
    physics_timestep: float = Field(default=0.02, ge=0.005, le=0.05)
    frame_skip: int = Field(default=3, ge=1, le=10)
    agent_max_speed: float = Field(default=4.2, ge=1.0, le=10.0)
    agent_turn_speed: float = Field(default=5.0, ge=1.0, le=12.0)
    grab_radius: float = Field(default=1.65, ge=0.8, le=3.5)
    lock_radius: float = Field(default=2.0, ge=0.8, le=4.0)
    num_rays: int = Field(default=24, ge=8, le=64)
    ray_max_dist: float = Field(default=16.0, ge=4.0, le=40.0)
    vision_fov_deg: float = Field(default=135.0, ge=45.0, le=360.0)
    max_entities_obs: int = Field(default=16, ge=4, le=48)
    randomize_on_reset: bool = True
    include_rays_in_render: bool = True
    rewards: Dict[str, float] = Field(
        default_factory=lambda: {
            "hider_hidden_per_step": 0.1,
            "hider_seen_per_step": -0.1,
            "seeker_seeing_per_step": 0.1,
            "seeker_blind_per_step": -0.05,
            "hider_out_of_bounds_penalty": -1.0,
            "seeker_out_of_bounds_penalty": -1.0,
            "win_bonus": 2.0,
            "loss_penalty": -2.0,
            "team_reward_mix": 0.85,
        }
    )


class SquidGameConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    env_name: str = "squid_game"
    scenario_name: str = "Morphology Arena - Red Light Green Light"
    challenge_mode: Literal[
        "red_light_green_light", "stepping_bridge", "shrinking_arena", "obstacle_sprint"
    ] = "red_light_green_light"
    num_agents: int = Field(default=4, ge=1, le=8)
    arena_length: float = Field(default=24.0, ge=10.0, le=60.0)
    arena_width: float = Field(default=10.0, ge=6.0, le=24.0)
    max_steps: int = Field(default=360, ge=60, le=1800)
    physics_timestep: float = Field(default=0.01, ge=0.002, le=0.03)
    frame_skip: int = Field(default=4, ge=1, le=10)
    action_scale: float = Field(default=1.0, ge=0.2, le=2.0)
    bridge_segments: int = Field(default=8, ge=4, le=16)
    red_light_min_steps: int = Field(default=28, ge=10, le=120)
    red_light_max_steps: int = Field(default=60, ge=15, le=200)
    green_light_min_steps: int = Field(default=40, ge=15, le=150)
    green_light_max_steps: int = Field(default=85, ge=20, le=240)
    shrink_start_ratio: float = Field(default=0.25, ge=0.0, le=0.8)
    shrink_rate: float = Field(default=0.012, ge=0.001, le=0.08)
    num_rays: int = Field(default=16, ge=6, le=48)
    ray_max_dist: float = Field(default=12.0, ge=3.0, le=30.0)
    enable_morphology_evolution: bool = True
    mutation_rate: float = Field(default=0.2, ge=0.0, le=1.0)
    morphologies: List[MorphologyDNA] = Field(default_factory=list)
    rewards: Dict[str, float] = Field(
        default_factory=lambda: {
            "progress_weight": 1.5,
            "survival_per_step": 0.02,
            "finish_bonus": 15.0,
            "elimination_penalty": -8.0,
            "energy_penalty": -0.004,
            "upright_bonus": 0.02,
            "red_light_move_penalty": -2.5,
        }
    )


class BoardGameConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    env_name: str = "board_chess"
    scenario_name: str = "Self-Play Chess Arena"
    game_type: Literal["chess", "battleship"] = "chess"
    max_moves: int = Field(default=220, ge=20, le=600)
    board_size: int = Field(default=10, ge=6, le=12)
    fleet_sizes: List[int] = Field(default_factory=lambda: [5, 4, 3, 3, 2])
    self_play_league_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    illegal_move_penalty: float = Field(default=-0.5, le=0.0)
    draw_penalty: float = Field(default=0.0, ge=-1.0, le=0.5)
    observation_history_len: int = Field(default=1, ge=1, le=8)
    rewards: Dict[str, float] = Field(
        default_factory=lambda: {
            "win": 1.0,
            "loss": -1.0,
            "draw": 0.0,
            "hit": 0.15,
            "sink": 0.45,
            "miss": -0.01,
            "step_penalty": -0.002,
        }
    )


class ConfigManager:
    """Thread-safe configuration loader, validator, patcher and atomic persister."""

    def __init__(self, project_root: Path | str = "C:/AI_Projekts") -> None:
        self.project_root = Path(project_root)
        self.configs_dir = self.project_root / "configs"
        self._lock = threading.RLock()
        self.global_cfg: GlobalConfig = self._load_global()
        self.scenario_cfgs: Dict[str, Dict[str, Any]] = {
            "hide_and_seek": self._load_scenario("hide_and_seek_default.json", HideAndSeekConfig).model_dump(),
            "squid_game": self._load_scenario("squid_game_default.json", SquidGameConfig).model_dump(),
            "board_chess": self._load_scenario("board_games_default.json", BoardGameConfig).model_dump(),
        }
        bs_cfg = copy.deepcopy(self.scenario_cfgs["board_chess"])
        bs_cfg["env_name"] = "board_battleship"
        bs_cfg["scenario_name"] = "Self-Play Battleship Arena"
        bs_cfg["game_type"] = "battleship"
        bs_cfg["max_moves"] = 200
        bs_custom_path = self.configs_dir / "battleship_custom.json"
        if bs_custom_path.exists():
            bs_cfg = deep_merge_dicts(bs_cfg, read_json(bs_custom_path))
        self.scenario_cfgs["board_battleship"] = BoardGameConfig.model_validate(bs_cfg).model_dump()

    def _apply_env_overrides(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        env_map = {
            "MARL_DEVICE": ("device", str),
            "MARL_NUM_WORKERS": ("num_workers", int),
            "MARL_SEED": ("seed", int),
            "MARL_ACTIVE_ENV": ("active_env", str),
        }
        for env_key, (cfg_key, caster) in env_map.items():
            val = os.getenv(env_key)
            if val is not None and val.strip() != "":
                raw[cfg_key] = caster(val.strip())
        if os.getenv("MARL_PORT"):
            raw.setdefault("server", {})["port"] = int(os.getenv("MARL_PORT", "8000"))
        return raw

    def _load_global(self) -> GlobalConfig:
        path = self.configs_dir / "default_global.json"
        if path.exists():
            raw = read_json(path)
        else:
            raw = {}
        raw = self._apply_env_overrides(raw)
        return GlobalConfig.model_validate(raw)

    def _load_scenario(self, filename: str, schema: type[BaseModel]) -> BaseModel:
        path = self.configs_dir / filename
        if path.exists():
            raw = read_json(path)
        else:
            raw = {}
        return schema.model_validate(raw)

    def get_global(self) -> GlobalConfig:
        with self._lock:
            return self.global_cfg.model_copy(deep=True)

    def get_scenario_dict(self, env_name: str) -> Dict[str, Any]:
        with self._lock:
            if env_name not in self.scenario_cfgs:
                return {}
            return copy.deepcopy(self.scenario_cfgs[env_name])

    def update_global(self, patch: Dict[str, Any], persist: bool = False) -> GlobalConfig:
        with self._lock:
            merged = deep_merge_dicts(self.global_cfg.model_dump(), patch)
            validated = GlobalConfig.model_validate(merged)
            self.global_cfg = validated
            if persist:
                atomic_write_json(self.configs_dir / "default_global.json", validated.model_dump())
            return validated.model_copy(deep=True)

    def update_scenario(
        self,
        env_name: str,
        patch: Dict[str, Any],
        persist: bool = False,
    ) -> Dict[str, Any]:
        schema_map: Dict[str, type[BaseModel]] = {
            "hide_and_seek": HideAndSeekConfig,
            "squid_game": SquidGameConfig,
            "board_chess": BoardGameConfig,
            "board_battleship": BoardGameConfig,
        }
        with self._lock:
            current = self.scenario_cfgs.get(env_name, {})
            merged = deep_merge_dicts(current, patch)
            if env_name in schema_map:
                merged = schema_map[env_name].model_validate(merged).model_dump()
            self.scenario_cfgs[env_name] = merged
            if persist:
                filename_map = {
                    "hide_and_seek": "hide_and_seek_default.json",
                    "squid_game": "squid_game_default.json",
                    "board_chess": "board_games_default.json",
                    "board_battleship": "battleship_custom.json",
                }
                fname = filename_map.get(env_name, f"{env_name}_custom.json")
                atomic_write_json(self.configs_dir / fname, merged)
            return copy.deepcopy(merged)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    def ensure_runtime_dirs(self) -> None:
        s = self.global_cfg.storage
        for p in (s.data_dir, s.checkpoints_dir, s.exports_dir, s.logs_dir):
            self.resolve_path(p).mkdir(parents=True, exist_ok=True)
        self.resolve_path(s.db_path).parent.mkdir(parents=True, exist_ok=True)

    def resolve_torch_device(self) -> str:
        pref = self.global_cfg.device
        if pref == "cpu":
            return "cpu"
        try:
            import torch

            if pref == "cuda":
                return "cuda" if torch.cuda.is_available() else "cpu"
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
