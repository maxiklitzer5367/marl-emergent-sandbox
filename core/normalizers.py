"""Parallel Welford observation normalizers and discounted reward scalers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


class RunningMeanStd:
    """Numerically stable parallel Welford (Chan's algorithm) running statistics."""

    def __init__(
        self,
        shape: Tuple[int, ...] = (),
        epsilon: float = 1e-4,
        clip_value: float = 10.0,
    ) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.epsilon = float(epsilon)
        self.clip_value = float(clip_value)
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.var = np.ones(self.shape, dtype=np.float64)
        self.count = float(epsilon)
        self._mean_f32 = np.zeros(self.shape, dtype=np.float32)
        self._inv_std_f32 = np.ones(self.shape, dtype=np.float32)

    def _sync_f32_cache(self) -> None:
        self._mean_f32 = self.mean.astype(np.float32)
        self._inv_std_f32 = (1.0 / np.sqrt(self.var + 1e-8)).astype(np.float32)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return
        if arr.shape == self.shape:
            arr = arr[np.newaxis, ...]
        elif arr.ndim == len(self.shape) + 1 and arr.shape[1:] == self.shape:
            pass
        else:
            arr = arr.reshape((-1,) + self.shape)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: float,
    ) -> None:
        if batch_count <= 0.0:
            return
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / total_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / total_count, 1e-8)
        self.count = total_count
        self._sync_f32_cache()

    def merge(self, other: "RunningMeanStd") -> None:
        if other.shape != self.shape:
            raise ValueError(f"Cannot merge RMS shapes {self.shape} vs {other.shape}")
        if other.count <= other.epsilon:
            return
        self.update_from_moments(other.mean, other.var, other.count)

    def normalize(self, x: np.ndarray, clip: Optional[float] = None) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        out = (arr - self._mean_f32) * self._inv_std_f32
        limit = self.clip_value if clip is None else float(clip)
        if limit > 0.0:
            np.clip(out, -limit, limit, out=out)
        return np.nan_to_num(out, nan=0.0, posinf=limit, neginf=-limit, copy=False).astype(np.float32)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        denom = np.sqrt(self.var + 1e-8).astype(np.float32)
        return (arr * denom + self.mean.astype(np.float32)).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "epsilon": self.epsilon,
            "clip_value": self.clip_value,
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.shape = tuple(int(s) for s in state["shape"])
        self.epsilon = float(state.get("epsilon", self.epsilon))
        self.clip_value = float(state.get("clip_value", self.clip_value))
        self.mean = np.asarray(state["mean"], dtype=np.float64).reshape(self.shape)
        self.var = np.asarray(state["var"], dtype=np.float64).reshape(self.shape)
        self.count = float(state["count"])
        self._sync_f32_cache()


class RewardNormalizer:
    """Scales rewards by running std of discounted returns without shifting zero."""

    def __init__(self, num_envs: int, gamma: float = 0.995, clip_value: float = 10.0) -> None:
        self.num_envs = max(1, int(num_envs))
        self.gamma = float(gamma)
        self.clip_value = float(clip_value)
        self.returns = np.zeros(self.num_envs, dtype=np.float64)
        self.rms = RunningMeanStd(shape=(), clip_value=clip_value)

    def normalize(self, rewards: np.ndarray, dones: np.ndarray, update: bool = True) -> np.ndarray:
        r = np.asarray(rewards, dtype=np.float64).reshape(self.num_envs)
        d = np.asarray(dones, dtype=np.float64).reshape(self.num_envs)
        self.returns = self.returns * self.gamma + r
        if update:
            self.rms.update(self.returns)
        std = float(np.sqrt(self.rms.var + 1e-8))
        scaled = np.clip(r / max(std, 1e-4), -self.clip_value, self.clip_value)
        self.returns *= 1.0 - d
        return scaled.astype(np.float32)

    def reset(self, env_indices: Optional[Sequence[int]] = None) -> None:
        if env_indices is None:
            self.returns.fill(0.0)
        else:
            for idx in env_indices:
                if 0 <= idx < self.num_envs:
                    self.returns[idx] = 0.0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_envs": self.num_envs,
            "gamma": self.gamma,
            "clip_value": self.clip_value,
            "returns": self.returns.copy(),
            "rms": self.rms.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.gamma = float(state.get("gamma", self.gamma))
        self.clip_value = float(state.get("clip_value", self.clip_value))
        self.rms.load_state_dict(state["rms"])
        saved_ret = np.asarray(state.get("returns", []), dtype=np.float64)
        if saved_ret.shape == self.returns.shape:
            self.returns = saved_ret.copy()
        else:
            self.returns.fill(0.0)


class MultiGroupNormalizer:
    """Maintains separate RunningMeanStd trackers per policy group."""

    def __init__(self, clip_value: float = 10.0) -> None:
        self.clip_value = float(clip_value)
        self.vector_rms: Dict[str, RunningMeanStd] = {}
        self.entity_rms: Dict[str, RunningMeanStd] = {}

    def ensure_group(
        self,
        group: str,
        vector_dim: int,
        entity_feat_dim: Optional[int] = None,
    ) -> None:
        if group not in self.vector_rms or self.vector_rms[group].shape != (vector_dim,):
            self.vector_rms[group] = RunningMeanStd((vector_dim,), clip_value=self.clip_value)
        if entity_feat_dim is not None:
            if group not in self.entity_rms or self.entity_rms[group].shape != (entity_feat_dim,):
                self.entity_rms[group] = RunningMeanStd((entity_feat_dim,), clip_value=self.clip_value)

    def update_vector(self, group: str, batch: np.ndarray) -> None:
        if group not in self.vector_rms:
            dim = batch.shape[-1]
            self.vector_rms[group] = RunningMeanStd((dim,), clip_value=self.clip_value)
        self.vector_rms[group].update(batch)

    def normalize_vector(self, group: str, x: np.ndarray) -> np.ndarray:
        rms = self.vector_rms.get(group)
        if rms is None:
            return np.asarray(x, dtype=np.float32)
        return rms.normalize(x)

    def update_entities(self, group: str, entities: np.ndarray, mask: np.ndarray) -> None:
        valid = entities[mask > 0.5]
        if valid.size == 0:
            return
        if group not in self.entity_rms:
            self.entity_rms[group] = RunningMeanStd((valid.shape[-1],), clip_value=self.clip_value)
        self.entity_rms[group].update(valid)

    def normalize_entities(self, group: str, entities: np.ndarray, mask: np.ndarray) -> np.ndarray:
        rms = self.entity_rms.get(group)
        if rms is None:
            return np.asarray(entities, dtype=np.float32)
        normed = rms.normalize(entities)
        return normed * mask[..., np.newaxis].astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "clip_value": self.clip_value,
            "vector_rms": {k: v.state_dict() for k, v in self.vector_rms.items()},
            "entity_rms": {k: v.state_dict() for k, v in self.entity_rms.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.clip_value = float(state.get("clip_value", self.clip_value))
        self.vector_rms = {}
        for k, v in state.get("vector_rms", {}).items():
            rms = RunningMeanStd(tuple(v["shape"]), clip_value=self.clip_value)
            rms.load_state_dict(v)
            self.vector_rms[k] = rms
        self.entity_rms = {}
        for k, v in state.get("entity_rms", {}).items():
            rms = RunningMeanStd(tuple(v["shape"]), clip_value=self.clip_value)
            rms.load_state_dict(v)
            self.entity_rms[k] = rms
