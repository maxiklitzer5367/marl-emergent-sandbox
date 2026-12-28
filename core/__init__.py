"""Core Engine package for the MARL Emergent Sandbox."""

from core.config import (
    BoardGameConfig,
    ConfigManager,
    GlobalConfig,
    HideAndSeekConfig,
    MorphologyDNA,
    SquidGameConfig,
)
from core.metrics import MetricsHub, RollingWindow, collect_system_telemetry
from core.normalizers import MultiGroupNormalizer, RewardNormalizer, RunningMeanStd
from core.plugin_registry import EnvironmentRegistry, MARLEnvironment, REGISTRY
from core.seeding import SeedManager, capture_rng_state, derive_worker_seeds, restore_rng_state, seed_everything
from core.storage import SandboxDatabase, atomic_write_json, read_json, sha256_file
from core.types import (
    ActionSpec,
    AgentDescriptor,
    AgentObservation,
    EpisodeSummary,
    GameCategory,
    ObservationSpec,
    RenderConstraint,
    RenderFrame,
    RenderGeom,
    RenderRay,
    SpaceType,
    StepResult,
    TrainingMode,
)
from core.vec_env import BaseVecEnv, SubprocVecEnv, SyncVecEnv, make_vec_env

__all__ = [
    "ActionSpec",
    "AgentDescriptor",
    "AgentObservation",
    "BaseVecEnv",
    "BoardGameConfig",
    "ConfigManager",
    "EnvironmentRegistry",
    "EpisodeSummary",
    "GameCategory",
    "GlobalConfig",
    "HideAndSeekConfig",
    "MARLEnvironment",
    "MetricsHub",
    "MorphologyDNA",
    "MultiGroupNormalizer",
    "ObservationSpec",
    "REGISTRY",
    "RenderConstraint",
    "RenderFrame",
    "RenderGeom",
    "RenderRay",
    "RewardNormalizer",
    "RollingWindow",
    "RunningMeanStd",
    "SandboxDatabase",
    "SeedManager",
    "SpaceType",
    "SquidGameConfig",
    "StepResult",
    "SubprocVecEnv",
    "SyncVecEnv",
    "TrainingMode",
    "atomic_write_json",
    "capture_rng_state",
    "collect_system_telemetry",
    "derive_worker_seeds",
    "make_vec_env",
    "read_json",
    "restore_rng_state",
    "seed_everything",
    "sha256_file",
]
