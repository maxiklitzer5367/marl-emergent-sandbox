"""Real-time ring buffers, throughput trackers, system telemetry & DB metric flushing."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


class RollingWindow:
    """Thread-safe fixed-size numeric rolling statistics tracker."""

    def __init__(self, capacity: int = 200) -> None:
        self.capacity = max(1, int(capacity))
        self._buf: Deque[float] = deque(maxlen=self.capacity)

    def push(self, value: float) -> None:
        val = float(value)
        if np.isfinite(val):
            self._buf.append(val)

    def summary(self) -> Dict[str, float]:
        if not self._buf:
            return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "last": 0.0}
        arr = np.asarray(self._buf, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
            "last": round(float(arr[-1]), 4),
        }

    def values(self) -> List[float]:
        return list(self._buf)

    def load_values(self, vals: List[float]) -> None:
        self._buf.clear()
        for v in vals[-self.capacity :]:
            self.push(v)


class EMAMeter:
    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.value: Optional[float] = None

    def update(self, x: float) -> float:
        val = float(x)
        if not np.isfinite(val):
            return self.value if self.value is not None else 0.0
        if self.value is None:
            self.value = val
        else:
            self.value = (1.0 - self.alpha) * self.value + self.alpha * val
        return self.value

    def get(self) -> float:
        return 0.0 if self.value is None else float(self.value)


class RateTracker:
    """Sliding-window event throughput calculator (steps/sec, episodes/sec)."""

    def __init__(self, window_sec: float = 5.0) -> None:
        self.window_sec = max(0.5, float(window_sec))
        self._events: Deque[Tuple[float, float]] = deque()
        self.total: float = 0.0

    def add(self, amount: float = 1.0, now: Optional[float] = None) -> None:
        ts = time.perf_counter() if now is None else now
        self._events.append((ts, float(amount)))
        self.total += float(amount)
        self._trim(ts)

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def rate(self, now: Optional[float] = None) -> float:
        ts = time.perf_counter() if now is None else now
        self._trim(ts)
        if len(self._events) < 2:
            return 0.0
        span = max(1e-3, ts - self._events[0][0])
        sum_amount = sum(item[1] for item in self._events)
        return float(sum_amount / span)


def collect_system_telemetry() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cpu_percent": 0.0,
        "cpu_cores": os.cpu_count() or 1,
        "ram_used_mb": 0.0,
        "ram_total_mb": 0.0,
        "ram_percent": 0.0,
        "gpu_available": False,
        "gpu_name": None,
        "gpu_mem_used_mb": 0.0,
        "gpu_mem_total_mb": 0.0,
    }
    if psutil is not None:
        try:
            info["cpu_percent"] = round(float(psutil.cpu_percent(interval=None)), 1)
            mem = psutil.virtual_memory()
            info["ram_used_mb"] = round(mem.used / (1024 * 1024), 1)
            info["ram_total_mb"] = round(mem.total / (1024 * 1024), 1)
            info["ram_percent"] = round(float(mem.percent), 1)
        except Exception:
            pass
    if torch is not None and torch.cuda.is_available():
        try:
            info["gpu_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["gpu_mem_used_mb"] = round((total_b - free_b) / (1024 * 1024), 1)
            info["gpu_mem_total_mb"] = round(total_b / (1024 * 1024), 1)
        except Exception:
            pass
    return info


class MetricsHub:
    """Central telemetry hub storing live curve series and batch-flushing to SQLite."""

    def __init__(
        self,
        db: Optional[Any] = None,
        max_live_points: int = 400,
        flush_interval_sec: float = 5.0,
    ) -> None:
        self.db = db
        self.max_live_points = max(50, int(max_live_points))
        self.flush_interval_sec = max(0.5, float(flush_interval_sec))
        self._lock = threading.RLock()
        self._series: Dict[str, Deque[Dict[str, float]]] = {}
        self._windows: Dict[str, RollingWindow] = {}
        self._pending_db_rows: List[Tuple[Optional[str], str, int, int, str, float, str, float]] = []
        self._last_flush = time.time()
        self.sps_tracker = RateTracker(window_sec=5.0)
        self.eps_tracker = RateTracker(window_sec=10.0)
        self.latest_scalars: Dict[str, float] = {}
        self._run_id: Optional[str] = None
        self._env_name: str = "unknown"
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass

    def bind_run(self, run_id: str, env_name: str) -> None:
        with self._lock:
            self._run_id = run_id
            self._env_name = env_name

    def record_steps(self, num_steps: int) -> None:
        with self._lock:
            self.sps_tracker.add(num_steps)

    def record_episodes(self, num_episodes: int = 1) -> None:
        with self._lock:
            self.eps_tracker.add(num_episodes)

    def log_scalar(
        self,
        metric_name: str,
        value: float,
        step: int,
        episode: int,
        group_name: str = "global",
        env_name: Optional[str] = None,
        persist: bool = True,
    ) -> None:
        val = float(value)
        if not np.isfinite(val):
            return
        now = time.time()
        target_env = env_name or self._env_name
        key = f"{metric_name}:{group_name}"
        with self._lock:
            buf = self._series.get(key)
            if buf is None:
                buf = deque(maxlen=self.max_live_points)
                self._series[key] = buf
            buf.append(
                {
                    "step": int(step),
                    "episode": int(episode),
                    "value": round(val, 5),
                    "ts": round(now, 3),
                }
            )
            win = self._windows.get(key)
            if win is None:
                win = RollingWindow(capacity=150)
                self._windows[key] = win
            win.push(val)
            self.latest_scalars[key] = round(val, 5)
            if persist and self.db is not None:
                self._pending_db_rows.append(
                    (self._run_id, target_env, int(step), int(episode), metric_name, val, group_name, now)
                )

    def maybe_flush(self, force: bool = False) -> int:
        now = time.time()
        rows_to_write: List[Tuple[Optional[str], str, int, int, str, float, str, float]] = []
        with self._lock:
            if not self._pending_db_rows:
                return 0
            if not force and (now - self._last_flush) < self.flush_interval_sec:
                return 0
            rows_to_write = self._pending_db_rows
            self._pending_db_rows = []
            self._last_flush = now
        if self.db is not None and rows_to_write:
            self.db.log_metrics_batch(rows_to_write)
        return len(rows_to_write)

    def get_series(self, metric_name: str, group_name: str = "global") -> List[Dict[str, float]]:
        key = f"{metric_name}:{group_name}"
        with self._lock:
            return list(self._series.get(key, ()))

    def get_dashboard_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            series_copy = {k: list(v) for k, v in self._series.items()}
            summaries = {k: w.summary() for k, w in self._windows.items()}
            return {
                "env_name": self._env_name,
                "run_id": self._run_id,
                "sps": round(self.sps_tracker.rate(), 1),
                "eps": round(self.eps_tracker.rate(), 2),
                "latest": dict(self.latest_scalars),
                "summaries": summaries,
                "series": series_copy,
                "system": collect_system_telemetry(),
            }

    def clear_live(self) -> None:
        with self._lock:
            self._series.clear()
            self._windows.clear()
            self.latest_scalars.clear()

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "env_name": self._env_name,
                "series": {k: list(v) for k, v in self._series.items()},
                "latest_scalars": dict(self.latest_scalars),
            }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self._series.clear()
            self._windows.clear()
            for k, pts in state.get("series", {}).items():
                dq: Deque[Dict[str, float]] = deque(pts[-self.max_live_points :], maxlen=self.max_live_points)
                self._series[k] = dq
                win = RollingWindow(capacity=150)
                win.load_values([float(p["value"]) for p in dq])
                self._windows[k] = win
            self.latest_scalars = dict(state.get("latest_scalars", {}))
