"""Core data contracts, specifications and serializable render structures."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class SpaceType(str, Enum):
    BOX = "box"
    DISCRETE = "discrete"
    MULTI_DISCRETE = "multi_discrete"
    HYBRID = "hybrid"


class GameCategory(str, Enum):
    PHYSICS_3D = "physics_3d"
    MORPHOLOGY_3D = "morphology_3d"
    BOARD_GAME = "board_game"


class TrainingMode(str, Enum):
    HEADLESS_TURBO = "headless_turbo"
    ECO_TURBO = "eco_turbo"
    LIVE_SYNC = "live_sync"
    PAUSED = "paused"
    STEP = "step"


def _round_list(values: Any, precision: int = 4) -> List[float]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return [round(float(v), precision) for v in arr]


def to_json_compatible(value: Any) -> Any:
    """Recursively converts numpy/dataclass objects into compact JSON-safe values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return 0.0
        return round(value, 5)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        fv = float(value)
        if np.isnan(fv) or np.isinf(fv):
            return 0.0
        return round(fv, 5)
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            return value.tolist()
        if value.dtype.kind in ("i", "u"):
            return value.tolist()
        return np.round(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0), 4).tolist()
    if isinstance(value, dict):
        return {str(k): to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_compatible(v) for v in value]
    if hasattr(value, "to_dict"):
        return to_json_compatible(value.to_dict())
    return str(value)


@dataclass
class ObservationSpec:
    """Describes raw decentralized sensory observations for a policy group or agent."""

    vector_dim: int
    spatial_shape: Optional[Tuple[int, int, int]] = None  # (C, H, W) for board/grid envs
    entity_shape: Optional[Tuple[int, int]] = None        # (max_entities, feat_dim)
    action_mask_dim: Optional[int] = None
    sensor_tags: Tuple[str, ...] = ()
    zero_cheating_verified: bool = True

    def total_flat_dim(self) -> int:
        total = int(self.vector_dim)
        if self.spatial_shape is not None:
            total += int(np.prod(self.spatial_shape))
        if self.entity_shape is not None:
            total += int(np.prod(self.entity_shape))
        return total

    def validate_obs(self, obs: "AgentObservation") -> None:
        if obs.vector.ndim != 1 or obs.vector.shape[0] != self.vector_dim:
            raise ValueError(
                f"Observation vector mismatch: expected ({self.vector_dim},), got {obs.vector.shape}"
            )
        if not np.all(np.isfinite(obs.vector)):
            raise ValueError("Observation vector contains NaN or Inf values.")

        if self.spatial_shape is not None:
            if obs.spatial is None or tuple(obs.spatial.shape) != self.spatial_shape:
                got = None if obs.spatial is None else tuple(obs.spatial.shape)
                raise ValueError(
                    f"Observation spatial mismatch: expected {self.spatial_shape}, got {got}"
                )
            if not np.all(np.isfinite(obs.spatial)):
                raise ValueError("Observation spatial tensor contains NaN or Inf values.")

        if self.entity_shape is not None:
            if obs.entities is None or tuple(obs.entities.shape) != self.entity_shape:
                got = None if obs.entities is None else tuple(obs.entities.shape)
                raise ValueError(
                    f"Observation entities mismatch: expected {self.entity_shape}, got {got}"
                )
            if obs.entity_mask is None or obs.entity_mask.shape != (self.entity_shape[0],):
                raise ValueError(
                    f"Observation entity_mask mismatch: expected ({self.entity_shape[0]},)"
                )

        if self.action_mask_dim is not None:
            if obs.action_mask is None or obs.action_mask.shape != (self.action_mask_dim,):
                raise ValueError(
                    f"Observation action_mask mismatch: expected ({self.action_mask_dim},)"
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vector_dim": self.vector_dim,
            "spatial_shape": list(self.spatial_shape) if self.spatial_shape else None,
            "entity_shape": list(self.entity_shape) if self.entity_shape else None,
            "action_mask_dim": self.action_mask_dim,
            "sensor_tags": list(self.sensor_tags),
            "zero_cheating_verified": self.zero_cheating_verified,
        }


@dataclass
class ActionSpec:
    """Describes continuous, discrete, multi-discrete or hybrid action spaces."""

    space_type: SpaceType
    continuous_dim: int = 0
    low: Optional[np.ndarray] = None
    high: Optional[np.ndarray] = None
    n_discrete: int = 0
    nvec: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if self.space_type in (SpaceType.BOX, SpaceType.HYBRID) and self.continuous_dim > 0:
            if self.low is None:
                self.low = np.full((self.continuous_dim,), -1.0, dtype=np.float32)
            else:
                self.low = np.asarray(self.low, dtype=np.float32)
            if self.high is None:
                self.high = np.full((self.continuous_dim,), 1.0, dtype=np.float32)
            else:
                self.high = np.asarray(self.high, dtype=np.float32)

    def clip_continuous(self, action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32)
        if self.low is not None and self.high is not None:
            return np.clip(arr, self.low, self.high)
        return np.clip(arr, -1.0, 1.0)

    def sample(self, rng: np.random.Generator, mask: Optional[np.ndarray] = None) -> Any:
        if self.space_type == SpaceType.BOX:
            assert self.low is not None and self.high is not None
            return rng.uniform(self.low, self.high).astype(np.float32)
        if self.space_type == SpaceType.DISCRETE:
            if mask is not None:
                valid = np.flatnonzero(mask > 0.5)
                if valid.size > 0:
                    return int(rng.choice(valid))
            return int(rng.integers(0, self.n_discrete))
        if self.space_type == SpaceType.MULTI_DISCRETE:
            assert self.nvec is not None
            return np.array([int(rng.integers(0, n)) for n in self.nvec], dtype=np.int64)
        # Hybrid: dict with continuous + discrete components
        assert self.low is not None and self.high is not None
        cont = rng.uniform(self.low, self.high).astype(np.float32)
        if self.nvec is not None:
            disc = np.array([int(rng.integers(0, n)) for n in self.nvec], dtype=np.int64)
        else:
            disc = int(rng.integers(0, max(1, self.n_discrete)))
        return {"continuous": cont, "discrete": disc}

    def flat_dim(self) -> int:
        if self.space_type == SpaceType.BOX:
            return self.continuous_dim
        if self.space_type == SpaceType.DISCRETE:
            return self.n_discrete
        if self.space_type == SpaceType.MULTI_DISCRETE:
            return int(sum(self.nvec or ()))
        return self.continuous_dim + (int(sum(self.nvec)) if self.nvec else self.n_discrete)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "space_type": self.space_type.value,
            "continuous_dim": self.continuous_dim,
            "low": self.low.tolist() if self.low is not None else None,
            "high": self.high.tolist() if self.high is not None else None,
            "n_discrete": self.n_discrete,
            "nvec": list(self.nvec) if self.nvec is not None else None,
        }


@dataclass
class AgentDescriptor:
    """Static metadata describing an agent slot in a MARL environment."""

    agent_id: str
    team_id: str
    policy_group: str
    role: str
    morphology_id: Optional[str] = None
    color: Tuple[float, float, float, float] = (0.2, 0.75, 0.95, 1.0)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "team_id": self.team_id,
            "policy_group": self.policy_group,
            "role": self.role,
            "morphology_id": self.morphology_id,
            "color": [round(float(c), 3) for c in self.color],
            "metadata": to_json_compatible(self.metadata),
        }


@dataclass
class AgentObservation:
    """Container for decentralized raw sensory data passed to an RL agent."""

    vector: np.ndarray
    spatial: Optional[np.ndarray] = None
    entities: Optional[np.ndarray] = None
    entity_mask: Optional[np.ndarray] = None
    action_mask: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.vector = np.asarray(self.vector, dtype=np.float32)
        if self.spatial is not None:
            self.spatial = np.asarray(self.spatial, dtype=np.float32)
        if self.entities is not None:
            self.entities = np.asarray(self.entities, dtype=np.float32)
        if self.entity_mask is not None:
            self.entity_mask = np.asarray(self.entity_mask, dtype=np.float32)
        if self.action_mask is not None:
            self.action_mask = np.asarray(self.action_mask, dtype=np.float32)

    def sanitize(self) -> "AgentObservation":
        return AgentObservation(
            vector=np.nan_to_num(self.vector, nan=0.0, posinf=10.0, neginf=-10.0),
            spatial=(
                np.nan_to_num(self.spatial, nan=0.0, posinf=10.0, neginf=-10.0)
                if self.spatial is not None
                else None
            ),
            entities=(
                np.nan_to_num(self.entities, nan=0.0, posinf=10.0, neginf=-10.0)
                if self.entities is not None
                else None
            ),
            entity_mask=self.entity_mask.copy() if self.entity_mask is not None else None,
            action_mask=self.action_mask.copy() if self.action_mask is not None else None,
        )

    def copy(self) -> "AgentObservation":
        return AgentObservation(
            vector=self.vector.copy(),
            spatial=self.spatial.copy() if self.spatial is not None else None,
            entities=self.entities.copy() if self.entities is not None else None,
            entity_mask=self.entity_mask.copy() if self.entity_mask is not None else None,
            action_mask=self.action_mask.copy() if self.action_mask is not None else None,
        )


@dataclass
class StepResult:
    """Standardized multi-agent environment transition."""

    observations: Dict[str, AgentObservation]
    rewards: Dict[str, float]
    terminated: Dict[str, bool]
    truncated: Dict[str, bool]
    infos: Dict[str, Dict[str, Any]]
    global_state: Optional[np.ndarray] = None
    global_entities: Optional[np.ndarray] = None
    global_entity_mask: Optional[np.ndarray] = None
    episode_done: Optional[bool] = None
    episode_metrics: Dict[str, Any] = field(default_factory=dict)

    def is_episode_done(self) -> bool:
        if self.episode_done is not None:
            return bool(self.episode_done)
        if not self.observations:
            return True
        return all(
            bool(self.terminated.get(aid, False) or self.truncated.get(aid, False))
            for aid in self.observations
        )


@dataclass
class RenderGeom:
    """Geometry primitive synchronized directly to the Three.js WebGL viewport."""

    geom_id: str
    geom_type: str  # plane, box, sphere, capsule, cylinder, ramp, mesh
    name: str
    pos: Tuple[float, float, float]
    quat: Tuple[float, float, float, float]  # (w, x, y, z) MuJoCo convention
    size: Tuple[float, float, float]
    rgba: Tuple[float, float, float, float]
    team_id: str = "world"
    category: str = "static"  # static, wall, floor, movable, ramp, agent, limb, hazard, target
    cast_shadow: bool = True
    is_dynamic: bool = False
    is_locked: bool = False
    parent_body: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.geom_id,
            "t": self.geom_type,
            "n": self.name,
            "p": _round_list(self.pos, 3),
            "q": _round_list(self.quat, 4),
            "s": _round_list(self.size, 3),
            "c": _round_list(self.rgba, 3),
            "team": self.team_id,
            "cat": self.category,
            "sh": self.cast_shadow,
            "dyn": self.is_dynamic,
            "lk": self.is_locked,
            "pb": self.parent_body,
        }


@dataclass
class RenderRay:
    """Sensor ray visualization overlay ( strictly read-only for human observer )."""

    agent_id: str
    origin: Tuple[float, float, float]
    hit_pos: Tuple[float, float, float]
    hit_type: str
    distance: float
    max_distance: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "a": self.agent_id,
            "o": _round_list(self.origin, 3),
            "h": _round_list(self.hit_pos, 3),
            "ht": self.hit_type,
            "d": round(float(self.distance), 3),
            "md": round(float(self.max_distance), 2),
        }


@dataclass
class RenderConstraint:
    """Visual line/beam for grab constraints, vision links or finish gates."""

    label: str
    start: Tuple[float, float, float]
    end: Tuple[float, float, float]
    color: Tuple[float, float, float, float]
    active: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "l": self.label,
            "a": _round_list(self.start, 3),
            "b": _round_list(self.end, 3),
            "c": _round_list(self.color, 3),
            "on": self.active,
        }


@dataclass
class RenderFrame:
    """Complete snapshot consumed by 3D WebGL and 2D Canvas live viewports."""

    env_id: int
    env_name: str
    category: GameCategory
    episode: int
    step: int
    max_steps: int
    sim_time: float
    phase: str
    geoms: List[RenderGeom] = field(default_factory=list)
    rays: List[RenderRay] = field(default_factory=list)
    constraints: List[RenderConstraint] = field(default_factory=list)
    board_state: Optional[Dict[str, Any]] = None
    agents_hud: List[Dict[str, Any]] = field(default_factory=list)
    events: List[str] = field(default_factory=list)
    camera_hint: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "env_id": self.env_id,
            "env_name": self.env_name,
            "category": self.category.value,
            "episode": self.episode,
            "step": self.step,
            "max_steps": self.max_steps,
            "sim_time": round(float(self.sim_time), 3),
            "phase": self.phase,
            "geoms": [g.to_dict() for g in self.geoms],
            "rays": [r.to_dict() for r in self.rays],
            "constraints": [c.to_dict() for c in self.constraints],
            "board_state": to_json_compatible(self.board_state),
            "agents_hud": to_json_compatible(self.agents_hud),
            "events": list(self.events[-12:]),
            "camera_hint": to_json_compatible(self.camera_hint),
            "ts": round(float(self.timestamp), 3),
        }


@dataclass
class EpisodeSummary:
    """Aggregated summary emitted whenever an episode terminates or truncates."""

    episode_id: int
    env_name: str
    scenario_name: str
    steps: int
    duration_sec: float
    team_rewards: Dict[str, float]
    agent_rewards: Dict[str, float]
    agent_survival: Dict[str, int]
    winner_team: Optional[str]
    custom_stats: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "env_name": self.env_name,
            "scenario_name": self.scenario_name,
            "steps": int(self.steps),
            "duration_sec": round(float(self.duration_sec), 4),
            "team_rewards": {k: round(float(v), 4) for k, v in self.team_rewards.items()},
            "agent_rewards": {k: round(float(v), 4) for k, v in self.agent_rewards.items()},
            "agent_survival": {k: int(v) for k, v in self.agent_survival.items()},
            "winner_team": self.winner_team,
            "custom_stats": to_json_compatible(self.custom_stats),
            "timestamp": round(float(self.timestamp), 3),
        }
