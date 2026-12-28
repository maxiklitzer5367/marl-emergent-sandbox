"""Shared MuJoCo 3.x/4.x utilities: math, raycasting, line-of-sight & RenderFrame export."""

from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from core.types import RenderGeom, RenderRay

# MuJoCo geom groups:
#   0 = world geometry (floor, walls, boxes, ramps)
#   1 = agent bodies & limbs
#   2 = visual-only markers (finish lines, lock halos - excluded from raycasts)
RAYCAST_GEOM_GROUPS = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)

# Lightweight integer category codes for zero-allocation raycast classification
_CAT_STATIC = 0
_CAT_MOVABLE = 1
_CAT_RAMP = 2
_CAT_AGENT = 3
_CAT_NAMES = ("static", "movable", "ramp", "agent")
# Collision-free cache keyed by the live MjModel object (auto-evicted on GC).
# Never key by id(obj) alone because Python reuses addresses after _rebuild_world().
_MODEL_CAT_CACHE: "weakref.WeakKeyDictionary[Any, Tuple[int, Dict[str, Dict[str, Any]], List[int]]]" = (
    weakref.WeakKeyDictionary()
)


def _build_geom_cat_table(
    model: mujoco.MjModel,
    geom_meta: Dict[str, Dict[str, Any]],
) -> List[int]:
    ngeom = int(model.ngeom)
    table = [_CAT_STATIC] * ngeom
    for gid in range(ngeom):
        g_name = mj_id_to_name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        meta = geom_meta.get(g_name)
        if not meta:
            continue
        cat = str(meta.get("category", "static"))
        if meta.get("is_dynamic", False) and cat in ("movable", "box"):
            table[gid] = _CAT_MOVABLE
        elif cat == "ramp":
            table[gid] = _CAT_RAMP
        elif cat in ("agent", "limb"):
            table[gid] = _CAT_AGENT
    return table


def _get_geom_cat_table(
    model: mujoco.MjModel,
    geom_meta: Dict[str, Dict[str, Any]],
) -> List[int]:
    """Returns a collision-free geom_id -> category_code mapping without C-string lookups per ray."""
    ngeom = int(model.ngeom)
    try:
        cached = _MODEL_CAT_CACHE.get(model)
        if cached is not None and cached[0] == ngeom and cached[1] is geom_meta:
            return cached[2]
        table = _build_geom_cat_table(model, geom_meta)
        _MODEL_CAT_CACHE[model] = (ngeom, geom_meta, table)
        return table
    except TypeError:
        # C-extension MjModel builds that do not support weak references fall back safely.
        return _build_geom_cat_table(model, geom_meta)


_GEOM_TYPE_MAP = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}


def mj_name_to_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    return int(mujoco.mj_name2id(model, obj_type, name))


def mj_id_to_name(model: mujoco.MjModel, obj_type: mujoco.mjtObj, obj_id: int) -> str:
    res = mujoco.mj_id2name(model, obj_type, int(obj_id))
    return str(res) if res is not None else f"obj_{obj_id}"


def normalize_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def quat_to_yaw(quat: Sequence[float]) -> float:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


def quat_to_up_z(quat: Sequence[float]) -> float:
    """Returns world-Z component of the body's local +Z axis (1.0 = upright, -1.0 = inverted)."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    return float(1.0 - 2.0 * (x * x + y * y))


def quat_rotate_vec(quat: Sequence[float], vec: Sequence[float]) -> np.ndarray:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    qvec = np.array([x, y, z], dtype=np.float64)
    v = np.array([vx, vy, vz], dtype=np.float64)
    t = 2.0 * np.cross(qvec, v)
    return v + w * t + np.cross(qvec, t)


def world_to_local_2d(origin_xy: Sequence[float], yaw: float, target_xy: Sequence[float]) -> Tuple[float, float]:
    dx = float(target_xy[0]) - float(origin_xy[0])
    dy = float(target_xy[1]) - float(origin_xy[1])
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    return (c * dx - s * dy, s * dx + c * dy)


def mat3_to_quat(xmat_flat: np.ndarray) -> Tuple[float, float, float, float]:
    quat = np.zeros(4, dtype=np.float64)
    mat = np.ascontiguousarray(xmat_flat, dtype=np.float64).reshape(9)
    mujoco.mju_mat2Quat(quat, mat)
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def cast_single_ray(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    body_exclude: int = -1,
    geom_groups: Optional[np.ndarray] = RAYCAST_GEOM_GROUPS,
) -> Tuple[float, int]:
    """Casts one ray via MuJoCo C engine; returns (clamped_dist, hit_geom_id or -1)."""
    pnt = np.ascontiguousarray(origin, dtype=np.float64).reshape(3)
    vec = np.ascontiguousarray(direction, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return max_dist, -1
    vec = vec / norm
    geomid_out = np.array([-1], dtype=np.int32)
    dist = float(
        mujoco.mj_ray(
            model,
            data,
            pnt,
            vec,
            geom_groups,
            1,
            int(body_exclude),
            geomid_out,
        )
    )
    if dist < 0.0 or dist > max_dist:
        return max_dist, -1
    return dist, int(geomid_out[0])


def cast_ray_fan(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    agent_id: str,
    origin: np.ndarray,
    yaw: float,
    num_rays: int,
    max_dist: float,
    fov_rad: float,
    body_exclude: int,
    geom_meta: Dict[str, Dict[str, Any]],
    record_visual: bool = False,
) -> Tuple[np.ndarray, List[RenderRay]]:
    """Casts a horizontal fan of raw lidar/vision rays for one agent.

    Returns:
        features: shape (num_rays * 4,) with [norm_dist, is_movable, is_ramp, is_agent]
        visual_rays: list of RenderRay snapshots if record_visual=True
    """
    feats = np.zeros((num_rays, 4), dtype=np.float32)
    visual_rays: List[RenderRay] = []

    if num_rays == 1:
        angles = np.array([yaw], dtype=np.float64)
    elif fov_rad >= (2.0 * math.pi - 1e-3):
        angles = yaw + np.linspace(0.0, 2.0 * math.pi, num_rays, endpoint=False)
    else:
        angles = yaw + np.linspace(-0.5 * fov_rad, 0.5 * fov_rad, num_rays)

    orig_f64 = np.ascontiguousarray(origin, dtype=np.float64).reshape(3)
    direction = np.zeros(3, dtype=np.float64)
    geomid_out = np.array([-1], dtype=np.int32)
    inv_max_dist = 1.0 / max(1e-4, max_dist)
    body_exc = int(body_exclude)
    cat_table = _get_geom_cat_table(model, geom_meta)
    n_table = len(cat_table)

    for i, ang in enumerate(angles):
        ca = math.cos(float(ang))
        sa = math.sin(float(ang))
        direction[0] = ca
        direction[1] = sa
        direction[2] = 0.0
        geomid_out[0] = -1
        dist = float(
            mujoco.mj_ray(
                model,
                data,
                orig_f64,
                direction,
                RAYCAST_GEOM_GROUPS,
                1,
                body_exc,
                geomid_out,
            )
        )
        if dist < 0.0 or dist > max_dist:
            dist = max_dist
            hit_gid = -1
        else:
            hit_gid = int(geomid_out[0])

        feats[i, 0] = float(dist * inv_max_dist)
        hit_type = "none"
        if 0 <= hit_gid < n_table:
            code = cat_table[hit_gid]
            hit_type = _CAT_NAMES[code]
            if code == _CAT_MOVABLE:
                feats[i, 1] = 1.0
            elif code == _CAT_RAMP:
                feats[i, 2] = 1.0
            elif code == _CAT_AGENT:
                feats[i, 3] = 1.0

        if record_visual:
            visual_rays.append(
                RenderRay(
                    agent_id=agent_id,
                    origin=(float(orig_f64[0]), float(orig_f64[1]), float(orig_f64[2])),
                    hit_pos=(
                        float(orig_f64[0] + ca * dist),
                        float(orig_f64[1] + sa * dist),
                        float(orig_f64[2]),
                    ),
                    hit_type=hit_type,
                    distance=float(dist),
                    max_distance=float(max_dist),
                )
            )

    return feats.reshape(-1), visual_rays


def line_of_sight_clear(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    target: np.ndarray,
    source_body_id: int,
    target_body_id: int,
    fov_cos_half: Optional[float] = None,
    source_yaw: Optional[float] = None,
    max_dist: float = 40.0,
) -> bool:
    """Checks distance, optional FoV cone and exact MuJoCo occlusion between two points."""
    delta = np.asarray(target, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    if dist < 1e-4:
        return True
    if dist > max_dist:
        return False

    direction = delta / dist
    if fov_cos_half is not None and source_yaw is not None:
        fwd = np.array([math.cos(source_yaw), math.sin(source_yaw)], dtype=np.float64)
        horiz = delta[:2]
        h_norm = float(np.linalg.norm(horiz))
        if h_norm > 1e-5:
            cos_ang = float(np.dot(fwd, horiz / h_norm))
            if cos_ang < fov_cos_half:
                return False

    hit_dist, hit_gid = cast_single_ray(
        model,
        data,
        origin,
        direction,
        max_dist=dist + 0.25,
        body_exclude=source_body_id,
    )
    if hit_gid < 0:
        return True
    hit_body_id = int(model.geom_bodyid[hit_gid])
    if hit_body_id == target_body_id:
        return True
    return hit_dist >= (dist - 0.12)


def extract_render_geoms(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_meta: Dict[str, Dict[str, Any]],
    locked_bodies: Optional[set[str]] = None,
    rgba_overrides: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
) -> List[RenderGeom]:
    """Serializes all visible MuJoCo geoms into Three.js-compatible RenderGeom snapshots."""
    geoms: List[RenderGeom] = []
    locked = locked_bodies or set()
    overrides = rgba_overrides or {}

    for gid in range(int(model.ngeom)):
        g_type_int = int(model.geom_type[gid])
        g_type = _GEOM_TYPE_MAP.get(g_type_int)
        if g_type is None:
            continue
        g_name = mj_id_to_name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        meta = geom_meta.get(g_name, {})
        if meta.get("hidden", False):
            continue

        body_id = int(model.geom_bodyid[gid])
        body_name = mj_id_to_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        pos = data.geom_xpos[gid]
        quat = mat3_to_quat(data.geom_xmat[gid])
        sz = model.geom_size[gid]

        if g_name in overrides:
            rgba = overrides[g_name]
        elif "rgba" in meta:
            rgba = tuple(float(c) for c in meta["rgba"])  # type: ignore[assignment]
        else:
            rgba = tuple(float(c) for c in model.geom_rgba[gid])  # type: ignore[assignment]

        is_locked = body_name in locked
        if is_locked and g_name not in overrides:
            # Visual observer tint for locked obstacles (does not leak into agent sensors!)
            rgba = (
                min(1.0, rgba[0] * 0.65 + 0.12),
                min(1.0, rgba[1] * 0.72 + 0.25),
                min(1.0, rgba[2] * 0.65 + 0.35),
                rgba[3],
            )

        category = str(meta.get("category", "static"))
        geoms.append(
            RenderGeom(
                geom_id=g_name,
                geom_type=g_type,
                name=meta.get("label", g_name),
                pos=(float(pos[0]), float(pos[1]), float(pos[2])),
                quat=quat,
                size=(float(sz[0]), float(sz[1]), float(sz[2])),
                rgba=(rgba[0], rgba[1], rgba[2], rgba[3]),
                team_id=str(meta.get("team_id", "world")),
                category=category,
                cast_shadow=(category != "floor" and g_type != "plane"),
                is_dynamic=bool(meta.get("is_dynamic", False)),
                is_locked=is_locked,
                parent_body=body_name,
            )
        )
    return geoms