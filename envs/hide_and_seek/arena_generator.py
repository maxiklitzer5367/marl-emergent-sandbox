"""Prefab and procedural MJCF arena generator for 3D Physics Hide & Seek."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class WallRect:
    cx: float
    cy: float
    hx: float
    hy: float
    height: float
    name: str


@dataclass
class ArenaBlueprint:
    xml_string: str
    half_size: float
    wall_height: float
    seeker_body_names: List[str]
    hider_body_names: List[str]
    box_body_names: List[str]
    ramp_body_names: List[str]
    movable_body_names: List[str]
    wall_rects: List[WallRect] = field(default_factory=list)
    geom_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    initial_poses: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)


def _rect_overlaps_circle(rect: WallRect, x: float, y: float, radius: float) -> bool:
    dx = max(abs(x - rect.cx) - rect.hx, 0.0)
    dy = max(abs(y - rect.cy) - rect.hy, 0.0)
    return (dx * dx + dy * dy) < (radius * radius)


def _build_prefab_walls(preset: str, half: float, wall_h: float) -> List[WallRect]:
    walls: List[WallRect] = []
    t = 0.22
    if preset == "open_court":
        # Two small cover pillars in opposite quadrants
        walls.append(WallRect(-half * 0.35, -half * 0.25, 1.1, t, wall_h, "pillar_0"))
        walls.append(WallRect(half * 0.35, half * 0.25, 1.1, t, wall_h, "pillar_1"))
        return walls

    if preset == "maze_cross":
        arm = half * 0.48
        gap = 2.1
        walls.append(WallRect(0.0, half * 0.25 + gap * 0.45, t, arm * 0.42, wall_h, "cross_n"))
        walls.append(WallRect(0.0, -(half * 0.25 + gap * 0.45), t, arm * 0.42, wall_h, "cross_s"))
        walls.append(WallRect(half * 0.28 + gap * 0.42, 0.0, arm * 0.42, t, wall_h, "cross_e"))
        walls.append(WallRect(-(half * 0.28 + gap * 0.42), 0.0, arm * 0.42, t, wall_h, "cross_w"))
        return walls

    if preset == "fortress":
        # Inner bunker with two open doorways that hiders can discover how to barricade
        fw = half * 0.38
        door = 1.6
        seg = max(0.9, fw - door * 0.5)
        walls.append(WallRect(0.0, fw, fw, t, wall_h, "fort_n"))
        walls.append(WallRect(-door * 0.5 - seg * 0.5, -fw, seg * 0.5, t, wall_h, "fort_sl"))
        walls.append(WallRect(door * 0.5 + seg * 0.5, -fw, seg * 0.5, t, wall_h, "fort_sr"))
        walls.append(WallRect(-fw, 0.0, t, fw, wall_h, "fort_w"))
        walls.append(WallRect(fw, door * 0.5 + seg * 0.5, t, seg * 0.5, wall_h, "fort_en"))
        walls.append(WallRect(fw, -door * 0.5 - seg * 0.5, t, seg * 0.5, wall_h, "fort_es"))
        return walls

    # Default: quad_rooms (two dividing walls with generous doorways + corner chamber)
    room_x = -half * 0.16
    room_y = half * 0.14
    walls.append(WallRect(room_x, -half * 0.42, t, half * 0.32, wall_h, "quad_w1"))
    walls.append(WallRect(room_x, half * 0.58, t, half * 0.32, wall_h, "quad_w2"))
    walls.append(WallRect(half * 0.44, room_y, half * 0.34, t, wall_h, "quad_w3"))
    walls.append(WallRect(-half * 0.58, room_y, half * 0.24, t, wall_h, "quad_w4"))
    return walls


def _build_procedural_walls(
    half: float,
    wall_h: float,
    rng: np.random.Generator,
) -> List[WallRect]:
    """Generates randomized connected rooms while guaranteeing navigable doorways."""
    walls: List[WallRect] = []
    t = 0.22
    num_walls = int(rng.integers(3, 6))
    attempts = 0
    while len(walls) < num_walls and attempts < 80:
        attempts += 1
        horiz = bool(rng.random() < 0.5)
        length_half = float(rng.uniform(1.4, min(3.4, half * 0.46)))
        if horiz:
            cx = float(rng.uniform(-half + length_half + 1.8, half - length_half - 1.8))
            cy = float(rng.uniform(-half + 2.6, half - 2.6))
            cand = WallRect(cx, cy, length_half, t, wall_h, f"proc_wall_{len(walls)}")
        else:
            cx = float(rng.uniform(-half + 2.6, half - 2.6))
            cy = float(rng.uniform(-half + length_half + 1.8, half - length_half - 1.8))
            cand = WallRect(cx, cy, t, length_half, wall_h, f"proc_wall_{len(walls)}")

        # Require clearance from existing interior walls so corridors never pinch shut
        too_close = False
        for existing in walls:
            overlap_x = abs(cand.cx - existing.cx) < (cand.hx + existing.hx + 1.65)
            overlap_y = abs(cand.cy - existing.cy) < (cand.hy + existing.hy + 1.65)
            if overlap_x and overlap_y:
                too_close = True
                break
        if not too_close:
            walls.append(cand)
    return walls


def _sample_free_xy(
    half: float,
    walls: List[WallRect],
    placed: List[Tuple[float, float, float]],
    radius: float,
    rng: np.random.Generator,
    x_bounds: Tuple[float, float] | None = None,
    y_bounds: Tuple[float, float] | None = None,
    max_attempts: int = 250,
) -> Tuple[float, float]:
    xmin, xmax = x_bounds if x_bounds else (-half + radius + 0.55, half - radius - 0.55)
    ymin, ymax = y_bounds if y_bounds else (-half + radius + 0.55, half - radius - 0.55)
    for _ in range(max_attempts):
        x = float(rng.uniform(xmin, xmax))
        y = float(rng.uniform(ymin, ymax))
        if any(_rect_overlaps_circle(w, x, y, radius + 0.18) for w in walls):
            continue
        if any(math.hypot(x - px, y - py) < (radius + pr + 0.25) for px, py, pr in placed):
            continue
        return x, y
    # Safe fallback grid scan
    for gx in np.linspace(xmin, xmax, 10):
        for gy in np.linspace(ymin, ymax, 10):
            if any(_rect_overlaps_circle(w, float(gx), float(gy), radius + 0.08) for w in walls):
                continue
            if any(math.hypot(float(gx) - px, float(gy) - py) < (radius + pr + 0.08) for px, py, pr in placed):
                continue
            return float(gx), float(gy)
    return 0.0, 0.0


def generate_hide_and_seek_arena(
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> ArenaBlueprint:
    """Compiles a complete randomized or preset MuJoCo XML scene for Hide & Seek."""
    arena_size = float(cfg.get("arena_size", 14.0))
    half = 0.5 * arena_size
    wall_h = float(cfg.get("wall_height", 2.4))
    wall_hz = 0.5 * wall_h
    num_seekers = int(cfg.get("num_seekers", 2))
    num_hiders = int(cfg.get("num_hiders", 2))
    num_boxes = int(cfg.get("num_boxes", 4))
    num_elong = int(cfg.get("num_elongated_boxes", 2))
    num_ramps = int(cfg.get("num_ramps", 2))
    arena_mode = str(cfg.get("arena_mode", "procedural"))
    room_preset = str(cfg.get("room_preset", "quad_rooms"))

    if arena_mode == "procedural":
        interior_walls = _build_procedural_walls(half, wall_h, rng)
    else:
        interior_walls = _build_prefab_walls(room_preset, half, wall_h)

    geom_meta: Dict[str, Dict[str, Any]] = {}
    initial_poses: Dict[str, Tuple[float, float, float, float]] = {}
    placed: List[Tuple[float, float, float]] = []

    xml_parts: List[str] = [
        '<mujoco model="hide_and_seek_arena">',
        '  <compiler angle="degree" coordinate="local"/>',
        f'  <option timestep="{float(cfg.get("physics_timestep", 0.02))}" gravity="0 0 -9.81" iterations="25" solver="PGS"/>',
        '  <default>',
        '    <geom condim="3" friction="0.7 0.02 0.005" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>',
        '  </default>',
        '  <asset>',
        '    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256" rgb1="0.16 0.19 0.25" rgb2="0.20 0.24 0.31"/>',
        '    <material name="floor_mat" texture="grid_tex" texrepeat="12 12" reflectance="0.08"/>',
        '  </asset>',
        '  <worldbody>',
        '    <light name="sun_key" pos="4 -5 14" dir="-0.3 0.3 -1" diffuse="0.9 0.92 1.0" specular="0.3 0.3 0.3"/>',
        '    <light name="fill_light" pos="-8 8 10" dir="0.4 -0.4 -1" diffuse="0.35 0.42 0.55" specular="0.1 0.1 0.1"/>',
        f'    <geom name="floor" type="plane" size="{half + 1.0:.2f} {half + 1.0:.2f} 0.1" material="floor_mat" rgba="0.17 0.21 0.28 1" group="0" friction="0.8 0.02 0.005"/>',
    ]
    geom_meta["floor"] = {"category": "floor", "team_id": "world", "is_dynamic": False, "label": "Floor"}

    # Outer perimeter walls
    wt = 0.28
    perimeter = [
        ("perim_n", 0.0, half + wt, half + 2 * wt, wt),
        ("perim_s", 0.0, -half - wt, half + 2 * wt, wt),
        ("perim_e", half + wt, 0.0, wt, half + 2 * wt),
        ("perim_w", -half - wt, 0.0, wt, half + 2 * wt),
    ]
    for name, cx, cy, hx, hy in perimeter:
        xml_parts.append(
            f'    <geom name="{name}" type="box" pos="{cx:.3f} {cy:.3f} {wall_hz:.3f}" '
            f'size="{hx:.3f} {hy:.3f} {wall_hz:.3f}" rgba="0.28 0.33 0.43 1" group="0"/>'
        )
        geom_meta[name] = {"category": "wall", "team_id": "world", "is_dynamic": False, "label": name}

    # Interior room walls
    for w in interior_walls:
        xml_parts.append(
            f'    <geom name="{w.name}" type="box" pos="{w.cx:.3f} {w.cy:.3f} {wall_hz:.3f}" '
            f'size="{w.hx:.3f} {w.hy:.3f} {wall_hz:.3f}" rgba="0.34 0.40 0.52 1" group="0"/>'
        )
        geom_meta[w.name] = {"category": "wall", "team_id": "world", "is_dynamic": False, "label": w.name}

    box_body_names: List[str] = []
    ramp_body_names: List[str] = []
    movable_body_names: List[str] = []

    # Movable cube boxes (can be pushed, grabbed, or locked by Hiders)
    for i in range(num_boxes):
        hx = float(rng.uniform(0.55, 0.72))
        hy = float(rng.uniform(0.55, 0.72))
        hz = 0.62
        radius = math.hypot(hx, hy)
        x, y = _sample_free_xy(half, interior_walls, placed, radius, rng)
        yaw_deg = float(rng.uniform(-180.0, 180.0))
        b_name = f"box_{i}"
        g_name = f"box_geom_{i}"
        placed.append((x, y, radius))
        box_body_names.append(b_name)
        movable_body_names.append(b_name)
        initial_poses[b_name] = (x, y, hz, math.radians(yaw_deg))
        xml_parts.append(
            f'    <body name="{b_name}" pos="{x:.3f} {y:.3f} {hz:.3f}" euler="0 0 {yaw_deg:.2f}">\n'
            f'      <freejoint name="{b_name}_fj"/>\n'
            f'      <geom name="{g_name}" type="box" size="{hx:.3f} {hy:.3f} {hz:.3f}" '
            f'mass="4.5" friction="0.65 0.04 0.01" rgba="0.88 0.66 0.24 1" group="0"/>\n'
            f'    </body>'
        )
        geom_meta[g_name] = {
            "category": "movable",
            "team_id": "world",
            "is_dynamic": True,
            "label": f"Crate {i}",
        }

    # Movable elongated wall planks (great for blocking doorways)
    for i in range(num_elong):
        hx = 1.45
        hy = 0.34
        hz = 0.68
        radius = math.hypot(hx, hy)
        x, y = _sample_free_xy(half, interior_walls, placed, radius, rng)
        yaw_deg = float(rng.uniform(-180.0, 180.0))
        b_name = f"plank_{i}"
        g_name = f"plank_geom_{i}"
        placed.append((x, y, radius))
        box_body_names.append(b_name)
        movable_body_names.append(b_name)
        initial_poses[b_name] = (x, y, hz, math.radians(yaw_deg))
        xml_parts.append(
            f'    <body name="{b_name}" pos="{x:.3f} {y:.3f} {hz:.3f}" euler="0 0 {yaw_deg:.2f}">\n'
            f'      <freejoint name="{b_name}_fj"/>\n'
            f'      <geom name="{g_name}" type="box" size="{hx:.3f} {hy:.3f} {hz:.3f}" '
            f'mass="6.2" friction="0.68 0.04 0.01" rgba="0.72 0.44 0.94 1" group="0"/>\n'
            f'    </body>'
        )
        geom_meta[g_name] = {
            "category": "movable",
            "team_id": "world",
            "is_dynamic": True,
            "label": f"Barricade {i}",
        }

    # Movable climbable ramps (tilted solid deck + back support wedge block)
    for i in range(num_ramps):
        slope_deg = 22.0
        slope_rad = math.radians(slope_deg)
        hl = 1.55
        hw = 0.72
        ht = 0.08
        # Lowest corner of tilted slab sits cleanly at z = 0 (deck_z = hl*sin + ht*cos)
        deck_z = hl * math.sin(slope_rad) + ht * math.cos(slope_rad)
        top_z = deck_z + hl * math.sin(slope_rad)
        support_hz = max(0.15, 0.5 * (top_z - ht))
        support_hx = 0.42
        support_x = hl * math.cos(slope_rad) - support_hx

        radius = math.hypot(hl, hw)
        x, y = _sample_free_xy(half, interior_walls, placed, radius, rng)
        yaw_deg = float(rng.uniform(-180.0, 180.0))
        b_name = f"ramp_{i}"
        placed.append((x, y, radius))
        ramp_body_names.append(b_name)
        movable_body_names.append(b_name)
        initial_poses[b_name] = (x, y, 0.004, math.radians(yaw_deg))
        xml_parts.append(
            f'    <body name="{b_name}" pos="{x:.3f} {y:.3f} 0.004" euler="0 0 {yaw_deg:.2f}">\n'
            f'      <freejoint name="{b_name}_fj"/>\n'
            f'      <geom name="ramp_deck_{i}" type="box" pos="0 0 {deck_z:.3f}" euler="0 {-slope_deg:.2f} 0" '
            f'size="{hl:.3f} {hw:.3f} {ht:.3f}" mass="3.2" friction="0.92 0.03 0.01" rgba="0.16 0.84 0.72 1" group="0"/>\n'
            f'      <geom name="ramp_sup_{i}" type="box" pos="{support_x:.3f} 0 {support_hz:.3f}" '
            f'size="{support_hx:.3f} {hw * 0.96:.3f} {support_hz:.3f}" mass="4.0" friction="0.82 0.04 0.01" rgba="0.11 0.56 0.52 1" group="0"/>\n'
            f'    </body>'
        )
        geom_meta[f"ramp_deck_{i}"] = {
            "category": "ramp",
            "team_id": "world",
            "is_dynamic": True,
            "label": f"Ramp Deck {i}",
        }
        geom_meta[f"ramp_sup_{i}"] = {
            "category": "ramp",
            "team_id": "world",
            "is_dynamic": True,
            "label": f"Ramp Support {i}",
        }

    # Agents: Hiders spawn on positive-Y side, Seekers on negative-Y side (randomized within zones)
    agent_r = 0.44
    agent_half_len = 0.14
    agent_z = agent_r + agent_half_len + 0.005  # Exact capsule bottom clearance above z = 0 floor
    hider_body_names: List[str] = []
    seeker_body_names: List[str] = []

    for i in range(num_hiders):
        x, y = _sample_free_xy(
            half,
            interior_walls,
            placed,
            agent_r + 0.1,
            rng,
            y_bounds=(half * 0.18, half - 1.0),
        )
        yaw_deg = float(rng.uniform(-180.0, 180.0))
        b_name = f"hider_{i}"
        placed.append((x, y, agent_r + 0.1))
        hider_body_names.append(b_name)
        initial_poses[b_name] = (x, y, agent_z, math.radians(yaw_deg))
        xml_parts.append(
            f'    <body name="{b_name}" pos="{x:.3f} {y:.3f} {agent_z:.3f}" euler="0 0 {yaw_deg:.2f}">\n'
            f'      <freejoint name="{b_name}_fj"/>\n'
            f'      <geom name="{b_name}_body" type="capsule" size="{agent_r:.3f} 0.14" '
            f'mass="3.0" friction="0.45 0.01 0.005" rgba="0.18 0.72 1.0 1" group="1"/>\n'
            f'      <geom name="{b_name}_visor" type="box" pos="{agent_r * 0.85:.3f} 0 0.22" '
            f'size="0.10 0.24 0.09" mass="0.1" rgba="0.88 0.97 1.0 1" group="2" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )
        geom_meta[f"{b_name}_body"] = {
            "category": "agent",
            "team_id": "hiders",
            "is_dynamic": True,
            "label": f"Hider {i}",
        }
        geom_meta[f"{b_name}_visor"] = {
            "category": "agent",
            "team_id": "hiders",
            "is_dynamic": True,
            "label": f"Hider {i} Visor",
        }

    for i in range(num_seekers):
        x, y = _sample_free_xy(
            half,
            interior_walls,
            placed,
            agent_r + 0.1,
            rng,
            y_bounds=(-half + 1.0, -half * 0.18),
        )
        yaw_deg = float(rng.uniform(-180.0, 180.0))
        b_name = f"seeker_{i}"
        placed.append((x, y, agent_r + 0.1))
        seeker_body_names.append(b_name)
        initial_poses[b_name] = (x, y, agent_z, math.radians(yaw_deg))
        xml_parts.append(
            f'    <body name="{b_name}" pos="{x:.3f} {y:.3f} {agent_z:.3f}" euler="0 0 {yaw_deg:.2f}">\n'
            f'      <freejoint name="{b_name}_fj"/>\n'
            f'      <geom name="{b_name}_body" type="capsule" size="{agent_r:.3f} 0.14" '
            f'mass="3.2" friction="0.45 0.01 0.005" rgba="0.98 0.28 0.34 1" group="1"/>\n'
            f'      <geom name="{b_name}_visor" type="box" pos="{agent_r * 0.85:.3f} 0 0.22" '
            f'size="0.10 0.24 0.09" mass="0.1" rgba="1.0 0.88 0.42 1" group="2" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )
        geom_meta[f"{b_name}_body"] = {
            "category": "agent",
            "team_id": "seekers",
            "is_dynamic": True,
            "label": f"Seeker {i}",
        }
        geom_meta[f"{b_name}_visor"] = {
            "category": "agent",
            "team_id": "seekers",
            "is_dynamic": True,
            "label": f"Seeker {i} Visor",
        }

    xml_parts.append("  </worldbody>")
    xml_parts.append("</mujoco>")

    return ArenaBlueprint(
        xml_string="\n".join(xml_parts),
        half_size=half,
        wall_height=wall_h,
        seeker_body_names=seeker_body_names,
        hider_body_names=hider_body_names,
        box_body_names=box_body_names,
        ramp_body_names=ramp_body_names,
        movable_body_names=movable_body_names,
        wall_rects=interior_walls,
        geom_meta=geom_meta,
        initial_poses=initial_poses,
    )