"""Deterministic seeding across Python, NumPy, PyTorch & parallel workers."""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

import numpy as np


def derive_worker_seeds(base_seed: int, num_workers: int, stream_offset: int = 0) -> List[int]:
    """Uses NumPy SeedSequence to generate statistically independent worker seeds."""
    ss = np.random.SeedSequence(int(base_seed) + int(stream_offset) * 10007)
    children = ss.spawn(max(1, int(num_workers)))
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]


def seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    seed_int = int(seed) & 0xFFFFFFFF
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    try:
        import torch

        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_int)
            torch.cuda.manual_seed_all(seed_int)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass


def capture_rng_state(np_generator: Optional[np.random.Generator] = None) -> Dict[str, Any]:
    """Captures full RNG state for exact checkpoint resume."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy_legacy": np.random.get_state(),
    }
    if np_generator is not None:
        state["numpy_generator"] = np_generator.bit_generator.state
    try:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        else:
            state["torch_cuda"] = None
    except ImportError:
        state["torch_cpu"] = None
        state["torch_cuda"] = None
    return state


def restore_rng_state(
    state: Dict[str, Any],
    np_generator: Optional[np.random.Generator] = None,
) -> None:
    """Restores RNG states gracefully, handling CPU/CUDA environment changes."""
    if not state:
        return
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy_legacy" in state and state["numpy_legacy"] is not None:
        np.random.set_state(state["numpy_legacy"])
    if np_generator is not None and state.get("numpy_generator") is not None:
        np_generator.bit_generator.state = state["numpy_generator"]
    try:
        import torch

        cpu_state = state.get("torch_cpu")
        if cpu_state is not None:
            if not isinstance(cpu_state, torch.Tensor):
                cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
            torch.set_rng_state(cpu_state.cpu().to(torch.uint8))

        cuda_states = state.get("torch_cuda")
        if cuda_states is not None and torch.cuda.is_available():
            current_count = torch.cuda.device_count()
            safe_states = []
            for idx in range(min(current_count, len(cuda_states))):
                st = cuda_states[idx]
                if not isinstance(st, torch.Tensor):
                    st = torch.tensor(st, dtype=torch.uint8)
                safe_states.append(st.cpu().to(torch.uint8))
            if safe_states:
                torch.cuda.set_rng_state_all(safe_states)
    except Exception:
        # Gracefully continue if torch backend differs on restore machine
        pass


class SeedManager:
    """Tracks reproducible child seeds for episodes, workers and leagues."""

    def __init__(self, base_seed: int = 42) -> None:
        self.base_seed = int(base_seed)
        self._counter = 0
        self.rng = np.random.default_rng(self.base_seed)

    def next_seed(self) -> int:
        self._counter += 1
        return int(self.rng.integers(0, 2**31 - 1))

    def spawn_workers(self, num_workers: int) -> List[int]:
        self._counter += num_workers
        return derive_worker_seeds(self.base_seed, num_workers, stream_offset=self._counter)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_seed": self.base_seed,
            "counter": self._counter,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.base_seed = int(state.get("base_seed", self.base_seed))
        self._counter = int(state.get("counter", 0))
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]
