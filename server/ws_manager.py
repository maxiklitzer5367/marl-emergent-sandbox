"""Concurrent WebSocket connection manager with timeouts and backpressure drop."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Set

from fastapi import WebSocket

from core.types import to_json_compatible


class WebSocketManager:
    """Broadcasts live render frames and telemetry without ever stalling training."""

    def __init__(self, send_timeout_sec: float = 0.4) -> None:
        self.send_timeout_sec = max(0.05, float(send_timeout_sec))
        self._connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._connections.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(ws)

    @property
    def client_count(self) -> int:
        return len(self._connections)

    async def _send_one(self, ws: WebSocket, text_payload: str) -> bool:
        try:
            await asyncio.wait_for(ws.send_text(text_payload), timeout=self.send_timeout_sec)
            return True
        except Exception:
            return False

    async def send_json(self, ws: WebSocket, message_type: str, data: Dict[str, Any]) -> bool:
        payload = json.dumps(
            {"type": message_type, "data": to_json_compatible(data)},
            separators=(",", ":"),
        )
        ok = await self._send_one(ws, payload)
        if not ok:
            async with self._lock:
                self._connections.discard(ws)
        return ok

    async def broadcast_json(self, message_type: str, data: Dict[str, Any]) -> int:
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return 0
        payload = json.dumps(
            {"type": message_type, "data": to_json_compatible(data)},
            separators=(",", ":"),
        )
        results = await asyncio.gather(
            *(self._send_one(ws, payload) for ws in targets),
            return_exceptions=False,
        )
        dead = [ws for ws, ok in zip(targets, results) if not ok]
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)
        return len(targets) - len(dead)

    async def close_all(self) -> None:
        async with self._lock:
            targets = list(self._connections)
            self._connections.clear()
        for ws in targets:
            try:
                await ws.close()
            except Exception:
                pass