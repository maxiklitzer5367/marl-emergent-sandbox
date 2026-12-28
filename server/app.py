"""FastAPI application entry point orchestrating engine lifecycle, REST & WebSockets."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.config import ConfigManager
from core.metrics import MetricsHub
from core.plugin_registry import REGISTRY
from core.storage import SandboxDatabase
from core.types import TrainingMode
from rl.checkpoint import CheckpointManager
from rl.trainer_engine import TrainingEngine
from server.api_routes import router as api_router
from server.ws_manager import WebSocketManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def _broadcast_loop(app: FastAPI, stop_event: asyncio.Event) -> None:
    """Streams live frames (~30 FPS in Live mode, throttled preview in Turbo) & telemetry (~1 Hz)."""
    ws_mgr: WebSocketManager = app.state.ws_manager
    engine: TrainingEngine = app.state.engine
    metrics: MetricsHub = app.state.metrics
    last_telemetry = 0.0
    last_sent_sig = None

    while not stop_event.is_set():
        loop = asyncio.get_running_loop()
        if ws_mgr.client_count > 0:
            try:
                frame = await asyncio.to_thread(engine.get_live_frame_dict)
                if frame is not None:
                    sig = (frame.get("env_name"), frame.get("episode"), frame.get("step"), frame.get("phase"), frame.get("mode"))
                    if engine.mode != TrainingMode.PAUSED or sig != last_sent_sig:
                        last_sent_sig = sig
                        await ws_mgr.broadcast_json("frame", frame)

                now = loop.time()
                if (now - last_telemetry) >= 0.8:
                    last_telemetry = now
                    await ws_mgr.broadcast_json("status", engine.get_status())
                    await ws_mgr.broadcast_json("telemetry", metrics.get_dashboard_snapshot())
            except Exception:
                pass

        fps = max(5, min(60, int(app.state.config_mgr.get_global().broadcast_fps)))
        interval = (1.0 / fps) if engine.mode in (TrainingMode.LIVE_SYNC, TrainingMode.STEP) else (0.35 if engine.mode == TrainingMode.ECO_TURBO else 0.25)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            continue


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    config_mgr = ConfigManager(PROJECT_ROOT)
    config_mgr.ensure_runtime_dirs()
    global_cfg = config_mgr.get_global()

    db = SandboxDatabase(
        config_mgr.resolve_path(global_cfg.storage.db_path),
        busy_timeout_ms=global_cfg.storage.sqlite_busy_timeout_ms,
    )
    metrics = MetricsHub(
        db=db,
        max_live_points=400,
        flush_interval_sec=global_cfg.metrics_flush_interval_sec,
    )
    ckpt_mgr = CheckpointManager(
        checkpoints_dir=config_mgr.resolve_path(global_cfg.storage.checkpoints_dir),
        db=db,
        max_auto_checkpoints=global_cfg.max_auto_checkpoints,
    )
    ws_manager = WebSocketManager(send_timeout_sec=global_cfg.server.ws_send_timeout_sec)

    REGISTRY.discover_plugins()
    engine = TrainingEngine(config_mgr=config_mgr, db=db, metrics=metrics, checkpoint_mgr=ckpt_mgr)

    app.state.config_mgr = config_mgr
    app.state.db = db
    app.state.metrics = metrics
    app.state.checkpoint_mgr = ckpt_mgr
    app.state.ws_manager = ws_manager
    app.state.engine = engine

    await asyncio.to_thread(engine.initialize_env, global_cfg.active_env, global_cfg.num_workers, True)
    engine.start_loop()
    engine.set_mode(TrainingMode.PAUSED)

    stop_evt = asyncio.Event()
    broadcaster = asyncio.create_task(_broadcast_loop(app, stop_evt))

    try:
        yield
    finally:
        stop_evt.set()
        try:
            await asyncio.wait_for(broadcaster, timeout=2.5)
        except Exception:
            broadcaster.cancel()
        await asyncio.to_thread(engine.shutdown, True)
        await ws_manager.close_all()
        db.close()


def create_app() -> FastAPI:
    app = FastAPI(title="MARL Emergent Sandbox", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)

    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_index() -> FileResponse:
        return FileResponse(str(frontend_dir / "index.html"))

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        ws_mgr: WebSocketManager = app.state.ws_manager
        engine: TrainingEngine = app.state.engine
        metrics: MetricsHub = app.state.metrics
        await ws_mgr.connect(websocket)
        try:
            # Send immediate initial snapshot only to the newly connected client
            await ws_mgr.send_json(websocket, "status", engine.get_status())
            frame = await asyncio.to_thread(engine.get_live_frame_dict)
            if frame is not None:
                await ws_mgr.send_json(websocket, "frame", frame)
            await ws_mgr.send_json(websocket, "telemetry", metrics.get_dashboard_snapshot())

            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                m_type = msg.get("type")
                if m_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                elif m_type == "set_mode" and "mode" in msg:
                    engine.set_mode(str(msg["mode"]))
                elif m_type == "set_speed" and "speed" in msg:
                    engine.set_speed(float(msg["speed"]))
                elif m_type == "step":
                    engine.request_step(int(msg.get("count", 1)))
        except WebSocketDisconnect:
            pass
        finally:
            await ws_mgr.disconnect(websocket)

    return app


app = create_app()