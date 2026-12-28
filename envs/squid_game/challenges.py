"""Configurable Squid Game challenge builders (RLGL, Stepping Bridge, Shrinking Arena, Sprint)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

from envs.mujoco_utils import mj_name_to_id


@dataclass
class BridgePanel:
    geom_name: str
    row: int
    lane: int
    cx: float
    cy: float
    hx: float
    hy: float
    is_fragile: bool
    broken: bool = False


@dataclass
class ChallengeState:
    mode: str
    arena_length: float
    arena_width: float
    finish_x: float
    safe_radius: float
    light_state: str = "GREEN"  # GREEN, WARN, RED
    light_timer: int = 0
    bridge_panels: List[BridgePanel] = field(default_factory=list)
    geom_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    beacon_geom_name: str = ""
    shrink_wall_names: List[str] = field(default_factory=list)


def build_challenge_world_xml(
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[str, ChallengeState]:
    """Generates MJCF world geometry for the selected Squid Game survival challenge."""
    mode = str(cfg.get("challenge_mode", "red_light_green_light"))
    length = float(cfg.get("arena_length", 24.0))
    width = float(cfg.get("arena_width", 10.0))
    half_w = 0.5 * width
    finish_x = length - 2.0

    geom_meta: Dict[str, Dict[str, Any]] = {}
    lines: List[str] = []
    panels: List[BridgePanel] = []
    beacon_name = ""
    shrink_walls: List[str] = []

    if mode == "stepping_bridge":
        segs = int(cfg.get("bridge_segments", 8))
        start_len = 4.0
        end_len = 4.0
        gap_total = max(8.0, length - start_len - end_len)
        panel_dx = gap_total / segs
        hx = 0.43 * panel_dx
        hy = min(1.35, width * 0.22)
        lane_offsets = (-hy - 0.35, hy + 0.35)
        finish_x = start_len + gap_total + 1.2

        # Elevated start & finish platforms above dark abyss
        lines.append(
            f'    <geom name="start_plat" type="box" pos="{0.5 * start_len - 1.0:.3f} 0 -0.25" '
            f'size="{0.5 * start_len + 1.0:.3f} {half_w:.3f} 0.25" rgba="0.22 0.27 0.36 1" '
            f'group="0" contype="1" conaffinity="3"/>'
        )
        geom_meta["start_plat"] = {"category": "floor", "label": "Start Platform"}

        end_cx = start_len + gap_total + 0.5 * end_len
        lines.append(
            f'    <geom name="end_plat" type="box" pos="{end_cx:.3f} 0 -0.25" '
            f'size="{0.5 * end_len + 1.0:.3f} {half_w:.3f} 0.25" rgba="0.16 0.55 0.42 1" '
            f'group="0" contype="1" conaffinity="3"/>'
        )
        geom_meta["end_plat"] = {"category": "target", "label": "Finish Platform"}

        # Abyss floor far underneath for visual depth
        lines.append(
            f'    <geom name="abyss_floor" type="plane" pos="{length * 0.5:.2f} 0 -3.5" '
            f'size="30 20 0.1" rgba="0.06 0.04 0.08 1" group="2" contype="0" conaffinity="0"/>'
        )
        geom_meta["abyss_floor"] = {"category": "hazard", "label": "Abyss"}

        for r in range(segs):
            cx = start_len + (r + 0.5) * panel_dx
            fragile_lane = int(rng.integers(0, 2))
            for lane in (0, 1):
                cy = lane_offsets[lane]
                g_name = f"bridge_{r}_{lane}"
                is_frag = (lane == fragile_lane)
                # Both tiles look nearly identical (subtle tint only for human observer)
                rgba = (0.36, 0.72, 0.88, 0.72) if not is_frag else (0.38, 0.70, 0.86, 0.68)
                lines.append(
                    f'    <geom name="{g_name}" type="box" pos="{cx:.3f} {cy:.3f} -0.09" '
                    f'size="{hx:.3f} {hy:.3f} 0.09" rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" '
                    f'group="0" contype="1" conaffinity="3"/>'
                )
                geom_meta[g_name] = {
                    "category": "hazard" if is_frag else "floor",
                    "label": f"Tile R{r}L{lane}",
                    "rgba": rgba,
                }
                panels.append(
                    BridgePanel(
                        geom_name=g_name,
                        row=r,
                        lane=lane,
                        cx=cx,
                        cy=cy,
                        hx=hx,
                        hy=hy,
                        is_fragile=is_frag,
                    )
                )

        # Finish banner
        lines.append(
            f'    <geom name="finish_line" type="box" pos="{finish_x:.3f} 0 0.02" '
            f'size="0.18 {half_w:.3f} 0.02" rgba="0.18 0.96 0.56 1" group="2" contype="0" conaffinity="0"/>'
        )
        geom_meta["finish_line"] = {"category": "target", "label": "Finish Line"}

        return "\n".join(lines), ChallengeState(
            mode=mode,
            arena_length=length,
            arena_width=width,
            finish_x=finish_x,
            safe_radius=half_w,
            bridge_panels=panels,
            geom_meta=geom_meta,
        )

    if mode == "shrinking_arena":
        safe_r = max(4.5, min(length, width) * 0.62)
        lines.append(
            f'    <geom name="floor" type="plane" pos="0 0 0" size="25 25 0.1" '
            f'material="floor_mat" rgba="0.16 0.19 0.25 1" group="0" contype="1" conaffinity="3"/>'
        )
        geom_meta["floor"] = {"category": "floor", "label": "Arena Floor"}

        # 4 visual hazard boundary bars moving inward as zone shrinks
        wall_defs = [
            ("shrink_n", 0.0, safe_r, safe_r, 0.12),
            ("shrink_s", 0.0, -safe_r, safe_r, 0.12),
            ("shrink_e", safe_r, 0.0, 0.12, safe_r),
            ("shrink_w", -safe_r, 0.0, 0.12, safe_r),
        ]
        for name, wx, wy, hx, hy in wall_defs:
            shrink_walls.append(name)
            lines.append(
                f'    <geom name="{name}" type="box" pos="{wx:.3f} {wy:.3f} 0.35" '
                f'size="{hx:.3f} {hy:.3f} 0.35" rgba="0.98 0.20 0.28 0.72" '
                f'group="2" contype="0" conaffinity="0"/>'
            )
            geom_meta[name] = {"category": "hazard", "label": "Hazard Zone"}

        return "\n".join(lines), ChallengeState(
            mode=mode,
            arena_length=safe_r * 2.0,
            arena_width=safe_r * 2.0,
            finish_x=0.0,
            safe_radius=safe_r,
            geom_meta=geom_meta,
            shrink_wall_names=shrink_walls,
        )

    # Corridor challenges: red_light_green_light or obstacle_sprint
    lines.append(
        f'    <geom name="floor" type="plane" pos="{length * 0.45:.2f} 0 0" size="{length:.2f} {width + 4.0:.2f} 0.1" '
        f'material="floor_mat" rgba="0.18 0.21 0.28 1" group="0" contype="1" conaffinity="3"/>'
    )
    geom_meta["floor"] = {"category": "floor", "label": "Track Floor"}

    # Side lane guard rails
    for side, sy in (("rail_l", half_w + 0.2), ("rail_r", -half_w - 0.2)):
        lines.append(
            f'    <geom name="{side}" type="box" pos="{length * 0.45:.2f} {sy:.3f} 0.7" '
            f'size="{length * 0.55:.2f} 0.2 0.7" rgba="0.28 0.34 0.46 1" group="0" contype="1" conaffinity="3"/>'
        )
        geom_meta[side] = {"category": "wall", "label": side}

    # Start & Finish stripes
    lines.append(
        f'    <geom name="start_line" type="box" pos="0.0 0 0.015" size="0.16 {half_w:.3f} 0.015" '
        f'rgba="0.88 0.92 1.0 0.9" group="2" contype="0" conaffinity="0"/>'
    )
    geom_meta["start_line"] = {"category": "static", "label": "Start"}
    lines.append(
        f'    <geom name="finish_line" type="box" pos="{finish_x:.3f} 0 0.02" size="0.22 {half_w:.3f} 0.02" '
        f'rgba="0.16 0.96 0.56 1" group="2" contype="0" conaffinity="0"/>'
    )
    geom_meta["finish_line"] = {"category": "target", "label": "Finish"}

    if mode == "red_light_green_light":
        beacon_name = "signal_beacon"
        lines.append(
            f'    <geom name="beacon_pole" type="cylinder" pos="{finish_x + 1.2:.3f} 0 1.4" '
            f'size="0.14 1.4" rgba="0.25 0.28 0.36 1" group="0" contype="1" conaffinity="3"/>'
        )
        geom_meta["beacon_pole"] = {"category": "static", "label": "Signal Tower"}
        lines.append(
            f'    <geom name="{beacon_name}" type="sphere" pos="{finish_x + 1.2:.3f} 0 3.1" '
            f'size="0.65" rgba="0.18 0.95 0.42 1" group="2" contype="0" conaffinity="0"/>'
        )
        geom_meta[beacon_name] = {"category": "target", "label": "Light Beacon"}
        light_timer = int(
            rng.integers(int(cfg.get("green_light_min_steps", 40)), int(cfg.get("green_light_max_steps", 85)) + 1)
        )
        return "\n".join(lines), ChallengeState(
            mode=mode,
            arena_length=length,
            arena_width=width,
            finish_x=finish_x,
            safe_radius=half_w,
            light_state="GREEN",
            light_timer=light_timer,
            geom_meta=geom_meta,
            beacon_geom_name=beacon_name,
        )

    # obstacle_sprint: low climbable hurdles + slalom pillars
    num_obstacles = 5
    for idx in range(num_obstacles):
        ox = 4.0 + idx * ((finish_x - 6.0) / max(1, num_obstacles - 1))
        if idx % 2 == 0:
            lines.append(
                f'    <geom name="hurdle_{idx}" type="box" pos="{ox:.3f} 0 0.14" '
                f'size="0.28 {half_w * 0.85:.3f} 0.14" rgba="0.96 0.62 0.18 1" '
                f'group="0" contype="1" conaffinity="3"/>'
            )
            geom_meta[f"hurdle_{idx}"] = {"category": "wall", "label": f"Hurdle {idx}"}
        else:
            side_y = float(rng.choice([-1.0, 1.0])) * half_w * 0.35
            lines.append(
                f'    <geom name="slalom_{idx}" type="box" pos="{ox:.3f} {side_y:.3f} 0.65" '
                f'size="0.32 {half_w * 0.42:.3f} 0.65" rgba="0.72 0.42 0.94 1" '
                f'group="0" contype="1" conaffinity="3"/>'
            )
            geom_meta[f"slalom_{idx}"] = {"category": "wall", "label": f"Slalom {idx}"}

    return "\n".join(lines), ChallengeState(
        mode=mode,
        arena_length=length,
        arena_width=width,
        finish_x=finish_x,
        safe_radius=half_w,
        geom_meta=geom_meta,
    )


def update_challenge_step(
    state: ChallengeState,
    step_idx: int,
    max_steps: int,
    cfg: Dict[str, Any],
    model: mujoco.MjModel,
    data: mujoco.MjData,
    agent_positions: Dict[str, Tuple[float, float, float]],
    rng: np.random.Generator,
) -> Tuple[Dict[str, Tuple[float, float, float, float]], List[str]]:
    """Advances challenge timers, shrinking zones & fragile bridge panels."""
    rgba_overrides: Dict[str, Tuple[float, float, float, float]] = {}
    events: List[str] = []

    if state.mode == "red_light_green_light":
        state.light_timer -= 1
        if state.light_timer <= 0:
            if state.light_state == "GREEN":
                state.light_state = "WARN"
                state.light_timer = 8
                events.append("YELLOW WARNING - Slow down!")
            elif state.light_state == "WARN":
                state.light_state = "RED"
                lo = int(cfg.get("red_light_min_steps", 28))
                hi = max(lo, int(cfg.get("red_light_max_steps", 60)))
                state.light_timer = int(rng.integers(lo, hi + 1))
                events.append("RED LIGHT - Freeze!")
            else:
                state.light_state = "GREEN"
                lo = int(cfg.get("green_light_min_steps", 40))
                hi = max(lo, int(cfg.get("green_light_max_steps", 85)))
                state.light_timer = int(rng.integers(lo, hi + 1))
                events.append("GREEN LIGHT - Move!")

        if state.beacon_geom_name:
            if state.light_state == "GREEN":
                rgba_overrides[state.beacon_geom_name] = (0.16, 0.96, 0.42, 1.0)
            elif state.light_state == "WARN":
                rgba_overrides[state.beacon_geom_name] = (0.98, 0.80, 0.16, 1.0)
            else:
                rgba_overrides[state.beacon_geom_name] = (0.98, 0.18, 0.24, 1.0)

    elif state.mode == "stepping_bridge":
        for panel in state.bridge_panels:
            if panel.broken:
                rgba_overrides[panel.geom_name] = (0.95, 0.16, 0.22, 0.18)
                continue
            if not panel.is_fragile:
                continue
            for _aid, (px, py, pz) in agent_positions.items():
                if (
                    abs(px - panel.cx) < (panel.hx + 0.18)
                    and abs(py - panel.cy) < (panel.hy + 0.18)
                    and -0.2 <= pz <= 1.35
                ):
                    panel.broken = True
                    gid = mj_name_to_id(model, mujoco.mjtObj.mjOBJ_GEOM, panel.geom_name)
                    if gid >= 0:
                        model.geom_contype[gid] = 0
                        model.geom_conaffinity[gid] = 0
                        model.geom_pos[gid, 2] = -2.4
                    rgba_overrides[panel.geom_name] = (0.95, 0.16, 0.22, 0.18)
                    events.append(f"Glass shattered at row {panel.row}!")
                    break

    elif state.mode == "shrinking_arena":
        start_step = int(max_steps * float(cfg.get("shrink_start_ratio", 0.25)))
        if step_idx >= start_step:
            shrink_rate = float(cfg.get("shrink_rate", 0.012))
            state.safe_radius = max(1.6, state.safe_radius - shrink_rate)
        r = state.safe_radius
        wall_updates = {
            "shrink_n": ((0.0, r, 0.35), (r, 0.12, 0.35)),
            "shrink_s": ((0.0, -r, 0.35), (r, 0.12, 0.35)),
            "shrink_e": ((r, 0.0, 0.35), (0.12, r, 0.35)),
            "shrink_w": ((-r, 0.0, 0.35), (0.12, r, 0.35)),
        }
        for name, (pos, sz) in wall_updates.items():
            gid = mj_name_to_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                model.geom_pos[gid] = pos
                model.geom_size[gid] = sz

    return rgba_overrides, events


def get_agent_spawn_poses(
    state: ChallengeState,
    num_agents: int,
    spawn_heights: List[float],
) -> List[Tuple[Tuple[float, float, float], float]]:
    poses: List[Tuple[Tuple[float, float, float], float]] = []
    if state.mode == "shrinking_arena":
        ring_r = min(state.safe_radius * 0.58, 3.2)
        for i in range(num_agents):
            ang = 2.0 * math.pi * i / max(1, num_agents)
            x = ring_r * math.cos(ang)
            y = ring_r * math.sin(ang)
            yaw = ang + math.pi
            poses.append(((x, y, spawn_heights[i]), yaw))
        return poses

    # Corridor start line spacing
    half_span = min(state.arena_width * 0.36, max(1.0, (num_agents - 1) * 0.95))
    ys = np.linspace(-half_span, half_span, num_agents) if num_agents > 1 else [0.0]
    for i in range(num_agents):
        sx = 0.7 if state.mode != "stepping_bridge" else 1.4
        poses.append(((sx, float(ys[i]), spawn_heights[i]), 0.0))
    return poses