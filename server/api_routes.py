"""REST API endpoints for control, scenarios, analytics, leaderboard, checkpoints & morphologies."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from core.plugin_registry import REGISTRY
from core.types import TrainingMode

router = APIRouter(prefix="/api")


def _engine(request: Request) -> Any:
    return request.app.state.engine


def _db(request: Request) -> Any:
    return request.app.state.db


def _cfg(request: Request) -> Any:
    return request.app.state.config_mgr


def _ckpt(request: Request) -> Any:
    return request.app.state.checkpoint_mgr


def _metrics(request: Request) -> Any:
    return request.app.state.metrics


class SwitchEnvRequest(BaseModel):
    env_name: str
    num_workers: Optional[int] = Field(default=None, ge=1, le=32)
    auto_resume: bool = True
    scenario_override: Optional[Dict[str, Any]] = None


class ModeRequest(BaseModel):
    mode: str


class SpeedRequest(BaseModel):
    speed_multiplier: float = Field(ge=0.05, le=100.0)


class StepRequest(BaseModel):
    count: int = Field(default=1, ge=1, le=50)


class RaysRequest(BaseModel):
    enabled: bool


class ScenarioPatchRequest(BaseModel):
    patch: Dict[str, Any]
    persist: bool = False


class GlobalPatchRequest(BaseModel):
    patch: Dict[str, Any]
    persist: bool = False


class SaveCheckpointRequest(BaseModel):
    tag: str = "manual"
    notes: str = ""
    is_pinned: bool = False


class LoadCheckpointRequest(BaseModel):
    checkpoint_id: str


class PinCheckpointRequest(BaseModel):
    checkpoint_id: str
    pinned: bool


class ApplyMorphologyRequest(BaseModel):
    agent_id: str
    dna: Dict[str, Any]


class AgentActionRequest(BaseModel):
    agent_id: str
    mutation_rate: float = Field(default=0.3, ge=0.02, le=1.0)


@router.get("/health")
async def health(request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    ws_mgr = request.app.state.ws_manager
    return {
        "ok": True,
        "active_env": eng.active_env_name,
        "mode": eng.mode.value,
        "ws_clients": ws_mgr.client_count,
    }


@router.get("/plugins")
async def list_plugins() -> Dict[str, Any]:
    REGISTRY.discover_plugins()
    return {"plugins": REGISTRY.list_plugins()}


@router.get("/status")
async def get_status(request: Request) -> Dict[str, Any]:
    return _engine(request).get_status()


@router.post("/env/switch")
async def switch_env(req: SwitchEnvRequest, request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    prev_mode = eng.mode
    try:
        eng.set_mode(TrainingMode.PAUSED)
        res = await asyncio.to_thread(
            eng.initialize_env,
            req.env_name,
            req.num_workers,
            req.auto_resume,
            req.scenario_override,
        )
        if prev_mode in (TrainingMode.HEADLESS_TURBO, TrainingMode.LIVE_SYNC):
            eng.set_mode(prev_mode)
        return {"ok": True, "result": res, "status": eng.get_status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/control/mode")
async def set_mode(req: ModeRequest, request: Request) -> Dict[str, Any]:
    try:
        status = _engine(request).set_mode(req.mode)
        return {"ok": True, "status": status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/control/speed")
async def set_speed(req: SpeedRequest, request: Request) -> Dict[str, Any]:
    val = _engine(request).set_speed(req.speed_multiplier)
    return {"ok": True, "speed_multiplier": val}


@router.post("/control/step")
async def step_once(req: StepRequest, request: Request) -> Dict[str, Any]:
    _engine(request).request_step(req.count)
    return {"ok": True, "queued_steps": req.count}


@router.post("/control/rays")
async def toggle_rays(req: RaysRequest, request: Request) -> Dict[str, Any]:
    enabled = _engine(request).set_include_rays(req.enabled)
    return {"ok": True, "include_rays": enabled}


@router.post("/control/reset_episode")
async def reset_episode(request: Request) -> Dict[str, Any]:
    try:
        frame = await asyncio.to_thread(_engine(request).reset_episode_live)
        return {"ok": True, "frame": frame.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/frame/latest")
async def latest_frame(request: Request) -> Dict[str, Any]:
    frame = await asyncio.to_thread(_engine(request).get_live_frame_dict)
    return {"frame": frame}


@router.get("/config/global")
async def get_global_config(request: Request) -> Dict[str, Any]:
    return _cfg(request).get_global().model_dump()


@router.patch("/config/global")
async def patch_global_config(req: GlobalPatchRequest, request: Request) -> Dict[str, Any]:
    try:
        updated = _cfg(request).update_global(req.patch, persist=req.persist)
        return {"ok": True, "config": updated.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/config/scenario/{env_name}")
async def get_scenario_config(env_name: str, request: Request) -> Dict[str, Any]:
    cfg = _cfg(request).get_scenario_dict(env_name)
    if not cfg:
        raise HTTPException(status_code=404, detail=f"Unknown scenario config for '{env_name}'")
    return {"env_name": env_name, "config": cfg}


@router.patch("/config/scenario")
async def patch_scenario_config(req: ScenarioPatchRequest, request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    prev_mode = eng.mode
    try:
        eng.set_mode(TrainingMode.PAUSED)
        updated = await asyncio.to_thread(eng.reconfigure_scenario, req.patch, req.persist)
        if prev_mode in (TrainingMode.HEADLESS_TURBO, TrainingMode.LIVE_SYNC):
            eng.set_mode(prev_mode)
        return {"ok": True, "config": updated, "status": eng.get_status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/metrics/live")
async def metrics_live(request: Request) -> Dict[str, Any]:
    return _metrics(request).get_dashboard_snapshot()


@router.get("/metrics/history")
async def metrics_history(
    request: Request,
    env_name: str = Query(...),
    metric_name: str = Query(...),
    group_name: str = Query(default="global"),
    run_id: Optional[str] = Query(default=None),
    max_points: int = Query(default=400, ge=20, le=2000),
) -> Dict[str, Any]:
    rows = _db(request).query_metrics(
        env_name=env_name,
        metric_name=metric_name,
        group_name=group_name,
        run_id=run_id,
        max_points=max_points,
    )
    return {"env_name": env_name, "metric_name": metric_name, "group_name": group_name, "points": rows}


@router.get("/leaderboard")
async def leaderboard(
    request: Request,
    env_name: Optional[str] = Query(default=None),
    policy_group: Optional[str] = Query(default=None),
    sort_by: str = Query(default="elo_rating"),
    limit: int = Query(default=100, ge=1, le=500),
) -> Dict[str, Any]:
    rows = _db(request).get_leaderboard(
        env_name=env_name,
        policy_group=policy_group,
        sort_by=sort_by,
        limit=limit,
    )
    return {"agents": rows}


@router.get("/elo/history")
async def elo_history(
    request: Request,
    agent_key: Optional[str] = Query(default=None),
    limit: int = Query(default=300, ge=10, le=2000),
) -> Dict[str, Any]:
    return {"history": _db(request).get_elo_history(agent_key=agent_key, limit=limit)}


@router.get("/matches")
async def recent_matches(
    request: Request,
    env_name: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> Dict[str, Any]:
    return {"matches": _db(request).get_recent_matches(env_name=env_name, limit=limit)}


@router.get("/hof")
async def hall_of_fame(
    request: Request,
    policy_group: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return {"snapshots": _engine(request).elo_league.list_hof_summaries(policy_group=policy_group)}


@router.get("/checkpoints")
async def list_checkpoints(
    request: Request,
    env_name: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> Dict[str, Any]:
    return {"checkpoints": _ckpt(request).list(env_name=env_name, limit=limit)}


@router.post("/checkpoints/save")
async def save_checkpoint(req: SaveCheckpointRequest, request: Request) -> Dict[str, Any]:
    try:
        info = await asyncio.to_thread(
            _engine(request).save_checkpoint,
            req.tag,
            False,
            req.notes,
            req.is_pinned,
        )
        return {"ok": True, "checkpoint": info}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/checkpoints/load")
async def load_checkpoint(req: LoadCheckpointRequest, request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    prev_mode = eng.mode
    try:
        eng.set_mode(TrainingMode.PAUSED)
        res = await asyncio.to_thread(eng.load_checkpoint, req.checkpoint_id, False)
        if prev_mode in (TrainingMode.HEADLESS_TURBO, TrainingMode.LIVE_SYNC):
            eng.set_mode(prev_mode)
        return {"ok": True, "result": res, "status": eng.get_status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/checkpoints/pin")
async def pin_checkpoint(req: PinCheckpointRequest, request: Request) -> Dict[str, Any]:
    ok = _ckpt(request).pin(req.checkpoint_id, req.pinned)
    if not ok:
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    return {"ok": True, "checkpoint_id": req.checkpoint_id, "pinned": req.pinned}


@router.delete("/checkpoints/{checkpoint_id}")
async def delete_checkpoint(checkpoint_id: str, request: Request) -> Dict[str, Any]:
    ok = _ckpt(request).delete(checkpoint_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    return {"ok": True, "deleted": checkpoint_id}


@router.get("/morphologies")
async def get_morphologies(request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    return {
        "active": eng.vec_env.morphologies if eng.vec_env is not None else {},
        "presets": _db(request).list_morphology_presets(),
    }


@router.post("/morphologies/apply")
async def apply_morphology(req: ApplyMorphologyRequest, request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    prev_mode = eng.mode
    try:
        eng.set_mode(TrainingMode.PAUSED)
        res = await asyncio.to_thread(eng.update_morphology, req.agent_id, req.dna)
        if prev_mode in (TrainingMode.HEADLESS_TURBO, TrainingMode.LIVE_SYNC):
            eng.set_mode(prev_mode)
        return {"ok": True, "result": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/morphologies/random")
async def random_morphology(req: AgentActionRequest, request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    prev_mode = eng.mode
    try:
        eng.set_mode(TrainingMode.PAUSED)
        res = await asyncio.to_thread(eng.generate_and_apply_random_morphology, req.agent_id)
        if prev_mode in (TrainingMode.HEADLESS_TURBO, TrainingMode.LIVE_SYNC):
            eng.set_mode(prev_mode)
        return {"ok": True, "result": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/morphologies/mutate")
async def mutate_morphology_endpoint(req: AgentActionRequest, request: Request) -> Dict[str, Any]:
    eng = _engine(request)
    prev_mode = eng.mode
    try:
        eng.set_mode(TrainingMode.PAUSED)
        res = await asyncio.to_thread(eng.mutate_and_apply_morphology, req.agent_id, req.mutation_rate)
        if prev_mode in (TrainingMode.HEADLESS_TURBO, TrainingMode.LIVE_SYNC):
            eng.set_mode(prev_mode)
        return {"ok": True, "result": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/morphologies/preset/{preset_id}")
async def delete_morphology_preset(preset_id: str, request: Request) -> Dict[str, Any]:
    ok = _db(request).delete_morphology_preset(preset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Preset not found")
    return {"ok": True, "deleted": preset_id}


@router.get("/storage/stats")
async def storage_stats(request: Request) -> Dict[str, Any]:
    return _db(request).get_storage_stats()

class EvalModeRequest(BaseModel):
    enabled: bool


@router.get("/overview")
async def get_overview(request: Request) -> Dict[str, Any]:
    return await asyncio.to_thread(_engine(request).get_overview)


@router.post("/control/eval_mode")
async def set_eval_mode(req: EvalModeRequest, request: Request) -> Dict[str, Any]:
    status = await asyncio.to_thread(_engine(request).set_eval_mode, req.enabled)
    return {"ok": True, "status": status}
