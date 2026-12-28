"""Atomic checkpoint persistence with SHA-256 verification and full resume support."""

from __future__ import annotations

import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from core.storage import SandboxDatabase, sha256_file


def _safe_tag(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text.strip())
    return cleaned[:48] or "manual"


class CheckpointManager:
    """Saves/restores complete RL state bundles atomically with DB tracking & pruning."""

    def __init__(
        self,
        checkpoints_dir: Path | str,
        db: SandboxDatabase,
        max_auto_checkpoints: int = 12,
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.db = db
        self.max_auto_checkpoints = max(2, int(max_auto_checkpoints))

    def save(
        self,
        payload: Dict[str, Any],
        env_name: str,
        run_id: Optional[str],
        tag: str = "auto",
        is_auto: bool = True,
        mean_reward: float = 0.0,
        notes: str = "",
        is_pinned: bool = False,
    ) -> Dict[str, Any]:
        ts = int(time.time())
        uid = uuid.uuid4().hex[:6]
        safe_env = _safe_tag(env_name)
        safe_tag = _safe_tag(tag)
        checkpoint_id = f"{safe_env}_{safe_tag}_{ts}_{uid}"
        target_path = self.checkpoints_dir / f"{checkpoint_id}.pt"

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{checkpoint_id}.", suffix=".tmp", dir=str(self.checkpoints_dir)
        )
        os.close(fd)
        try:
            torch.save(payload, tmp_name)
            with open(tmp_name, "rb+") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        digest = sha256_file(target_path)
        size_bytes = int(target_path.stat().st_size)
        total_steps = int(payload.get("total_steps", 0))
        total_episodes = int(payload.get("total_episodes", 0))
        scenario_cfg = payload.get("scenario_config", {})

        self.db.register_checkpoint(
            checkpoint_id=checkpoint_id,
            run_id=run_id,
            env_name=env_name,
            tag=tag,
            file_path=str(target_path),
            sha256=digest,
            total_steps=total_steps,
            total_episodes=total_episodes,
            mean_reward=float(mean_reward),
            size_bytes=size_bytes,
            is_auto=is_auto,
            config=scenario_cfg,
            notes=notes,
            is_pinned=is_pinned,
        )

        if is_auto:
            self.prune_auto(env_name)

        return {
            "checkpoint_id": checkpoint_id,
            "env_name": env_name,
            "tag": tag,
            "file_path": str(target_path),
            "sha256": digest,
            "size_bytes": size_bytes,
            "total_steps": total_steps,
            "total_episodes": total_episodes,
            "mean_reward": round(float(mean_reward), 4),
            "is_auto": is_auto,
            "is_pinned": is_pinned,
        }

    def load(
        self,
        checkpoint_id_or_path: str,
        verify_checksum: bool = True,
    ) -> Dict[str, Any]:
        record = self.db.get_checkpoint(checkpoint_id_or_path)
        if record is not None:
            path = Path(record["file_path"])
            expected_sha = record["sha256"]
        else:
            path = Path(checkpoint_id_or_path)
            if not path.is_absolute():
                path = self.checkpoints_dir / path
            expected_sha = ""

        if not path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")

        if verify_checksum and expected_sha:
            actual_sha = sha256_file(path)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Checkpoint integrity check failed for {path.name}: "
                    f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                )

        # PyTorch 2.6+ defaults to weights_only=True; full optimizer/RNG/normalizer bundles need False
        bundle = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(bundle, dict):
            raise ValueError(f"Invalid checkpoint payload type in {path}")
        return bundle

    def find_latest(self, env_name: str) -> Optional[Dict[str, Any]]:
        items = self.db.list_checkpoints(env_name=env_name, limit=25)
        for item in items:
            if Path(item["file_path"]).exists():
                return item
        return None

    def list(self, env_name: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        items = self.db.list_checkpoints(env_name=env_name, limit=limit)
        for item in items:
            item["exists_on_disk"] = Path(item["file_path"]).exists()
            item["size_mb"] = round(float(item["size_bytes"]) / (1024 * 1024), 2)
        return items

    def pin(self, checkpoint_id: str, pinned: bool) -> bool:
        return self.db.pin_checkpoint(checkpoint_id, pinned)

    def delete(self, checkpoint_id: str) -> bool:
        record = self.db.get_checkpoint(checkpoint_id)
        if record is None:
            return False
        path = Path(record["file_path"])
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        return self.db.delete_checkpoint_record(checkpoint_id)

    def prune_auto(self, env_name: str) -> int:
        items = self.db.list_checkpoints(env_name=env_name, limit=500)
        unpinned_auto = [i for i in items if i["is_auto"] and not i["is_pinned"] and i.get("tag") in ("auto", "shutdown", "pre_switch", "pre_reconfig")]
        if len(unpinned_auto) <= self.max_auto_checkpoints:
            return 0
        removed = 0
        for stale in unpinned_auto[self.max_auto_checkpoints :]:
            if self.delete(stale["checkpoint_id"]):
                removed += 1
        return removed