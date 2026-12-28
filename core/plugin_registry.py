"""MARL environment plugin contract, observation validator and dynamic registry."""

from __future__ import annotations

import importlib
import pkgutil
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np

from core.types import (
    ActionSpec,
    AgentDescriptor,
    AgentObservation,
    GameCategory,
    ObservationSpec,
    RenderFrame,
    StepResult,
)

FORBIDDEN_CHEAT_TAGS = frozenset(
    {
        "scripted_hint",
        "optimal_action",
        "strategy_label",
        "use_ramp_hint",
        "move_box_hint",
        "cheat_target",
        "hidden_enemy_pos",
        "ground_truth_ship_map",
    }
)


class MARLEnvironment(ABC):
    """Unified interface implemented by all 3D physics, morphology and board game modules."""

    ENV_NAME: str = "base_env"
    DISPLAY_NAME: str = "Base MARL Environment"
    CATEGORY: GameCategory = GameCategory.PHYSICS_3D
    DESCRIPTION: str = ""
    VERSION: str = "1.0.0"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        env_id: int = 0,
    ) -> None:
        self.config: Dict[str, Any] = dict(config or {})
        self.env_id: int = int(env_id)
        self.seed_value: int = 42 if seed is None else int(seed)
        self.rng: np.random.Generator = np.random.default_rng(self.seed_value)
        self.episode_count: int = 0
        self.step_count: int = 0
        self.sim_time: float = 0.0

    @abstractmethod
    def get_agent_descriptors(self) -> Dict[str, AgentDescriptor]:
        """Returns descriptor map for every agent slot."""

    @abstractmethod
    def get_obs_spec(self, agent_id: str) -> ObservationSpec:
        """Returns decentralized raw ObservationSpec for the given agent."""

    @abstractmethod
    def get_action_spec(self, agent_id: str) -> ActionSpec:
        """Returns ActionSpec for the given agent."""

    def get_global_state_spec(self) -> Optional[ObservationSpec]:
        """Optional centralized critic state spec (CTDE training only, never passed to actor)."""
        return None

    def get_global_state(self) -> Optional[Dict[str, np.ndarray]]:
        """Optional centralized state payload available right after reset/step."""
        return None

    def get_policy_groups(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for aid, desc in self.get_agent_descriptors().items():
            groups.setdefault(desc.policy_group, []).append(aid)
        return groups

    @abstractmethod
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, AgentObservation], Dict[str, Any]]:
        """Resets episode state and returns initial raw agent observations + info."""

    @abstractmethod
    def step(self, actions: Dict[str, Any]) -> StepResult:
        """Advances the simulation by one RL decision step."""

    @abstractmethod
    def build_render_frame(
        self,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        """Exports a read-only visual snapshot for Three.js or 2D Canvas live viewports."""

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Captures environment state for live replay/syncing or deterministic cloning."""
        return {
            "env_name": self.ENV_NAME,
            "episode_count": self.episode_count,
            "step_count": self.step_count,
            "sim_time": self.sim_time,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_snapshot(self, snapshot: Dict[str, Any]) -> None:
        self.episode_count = int(snapshot.get("episode_count", self.episode_count))
        self.step_count = int(snapshot.get("step_count", self.step_count))
        self.sim_time = float(snapshot.get("sim_time", self.sim_time))
        if "rng_state" in snapshot:
            self.rng.bit_generator.state = snapshot["rng_state"]

    def get_rng_state(self) -> Dict[str, Any]:
        return self.rng.bit_generator.state

    def set_rng_state(self, state: Dict[str, Any]) -> None:
        if state:
            self.rng.bit_generator.state = state

    def get_config(self) -> Dict[str, Any]:
        return dict(self.config)

    def reconfigure(self, config_patch: Dict[str, Any]) -> None:
        self.config.update(config_patch)

    def get_morphologies(self) -> Dict[str, Dict[str, Any]]:
        """Override in morphology-based environments to expose body DNA."""
        return {}

    def set_morphology(self, agent_id: str, dna: Dict[str, Any]) -> None:
        """Override in morphology-based environments to hot-swap agent body DNA."""
        raise NotImplementedError(f"{self.ENV_NAME} does not support dynamic morphology editing.")

    def validate_observations(self, obs_dict: Optional[Dict[str, AgentObservation]] = None) -> None:
        """Verifies all sensor specs exclude forbidden tags and hold finite data."""
        for aid in self.get_agent_descriptors():
            spec = self.get_obs_spec(aid)
            bad = FORBIDDEN_CHEAT_TAGS.intersection(t.lower() for t in spec.sensor_tags)
            if bad:
                raise RuntimeError(
                    f"Observation contract violation in {self.ENV_NAME}/{aid}: forbidden tags {sorted(bad)}"
                )
            if obs_dict is not None and aid in obs_dict:
                spec.validate_obs(obs_dict[aid])

    def validate_zero_cheating_contract(self, obs_dict: Optional[Dict[str, AgentObservation]] = None) -> None:
        """Backward-compatible alias for validate_observations."""
        self.validate_observations(obs_dict)

    def close(self) -> None:
        """Releases native resources (MuJoCo buffers, handles, etc.)."""
        return None


@dataclass
class PluginEntry:
    env_name: str
    display_name: str
    category: GameCategory
    description: str
    version: str
    factory: Callable[..., MARLEnvironment]
    module_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "env_name": self.env_name,
            "display_name": self.display_name,
            "category": self.category.value,
            "description": self.description,
            "version": self.version,
            "module_name": self.module_name,
            "metadata": self.metadata,
        }


class EnvironmentRegistry:
    """Thread-safe registry for pluggable MARL environments."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: Dict[str, PluginEntry] = {}
        self._loaded_modules: List[str] = []

    def register(
        self,
        env_cls: Optional[Type[MARLEnvironment]] = None,
        *,
        env_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Any:
        def _do_register(cls: Type[MARLEnvironment]) -> Type[MARLEnvironment]:
            name = env_name or getattr(cls, "ENV_NAME", "")
            if not name or name == "base_env":
                raise ValueError(f"Plugin class {cls.__name__} must define a unique ENV_NAME")
            with self._lock:
                entry = PluginEntry(
                    env_name=name,
                    display_name=getattr(cls, "DISPLAY_NAME", name),
                    category=getattr(cls, "CATEGORY", GameCategory.PHYSICS_3D),
                    description=getattr(cls, "DESCRIPTION", ""),
                    version=getattr(cls, "VERSION", "1.0.0"),
                    factory=cls,
                    module_name=cls.__module__,
                    metadata=dict(metadata or {}),
                )
                self._entries[name] = entry
                if cls.__module__ not in self._loaded_modules:
                    self._loaded_modules.append(cls.__module__)
            return cls

        if env_cls is not None:
            return _do_register(env_cls)
        return _do_register

    def discover_plugins(self, package_prefixes: Sequence[str] = ("envs",)) -> List[str]:
        """Safely imports plugin modules and collects all registered environments."""
        discovered: List[str] = []
        for prefix in package_prefixes:
            try:
                pkg = importlib.import_module(prefix)
            except ModuleNotFoundError:
                continue
            pkg_path = getattr(pkg, "__path__", None)
            if pkg_path is None:
                continue
            for mod_info in pkgutil.walk_packages(pkg_path, prefix=f"{prefix}."):
                if mod_info.name.endswith(".__main__"):
                    continue
                try:
                    importlib.import_module(mod_info.name)
                    if mod_info.name not in self._loaded_modules:
                        self._loaded_modules.append(mod_info.name)
                    discovered.append(mod_info.name)
                except Exception as exc:
                    # Keep discovery resilient while surfacing import failures explicitly
                    import sys

                    print(f"[PluginRegistry] Warning: failed importing {mod_info.name}: {exc}", file=sys.stderr)
        return discovered

    def get_loaded_modules(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._loaded_modules)

    def has_plugin(self, env_name: str) -> bool:
        with self._lock:
            return env_name in self._entries

    def list_plugins(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [entry.to_dict() for entry in self._entries.values()]

    def get_entry(self, env_name: str) -> PluginEntry:
        with self._lock:
            if env_name not in self._entries:
                available = sorted(self._entries.keys())
                raise KeyError(f"Unknown environment plugin '{env_name}'. Available: {available}")
            return self._entries[env_name]

    def create(
        self,
        env_name: str,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        env_id: int = 0,
    ) -> MARLEnvironment:
        entry = self.get_entry(env_name)
        return entry.factory(config=config, seed=seed, env_id=env_id)


REGISTRY = EnvironmentRegistry()
