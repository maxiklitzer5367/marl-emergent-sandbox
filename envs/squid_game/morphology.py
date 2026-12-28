"""Procedural articulated body compiler turning MorphologyDNA into MuJoCo MJCF rigs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from core.config import LimbSpec, MorphologyDNA


@dataclass
class CompiledAgentRig:
    agent_id: str
    dna: Dict[str, Any]
    torso_body_name: str
    freejoint_name: str
    joint_names: List[str]
    joint_ranges: List[Tuple[float, float]]
    actuator_names: List[str]
    body_names: List[str]
    limb_geom_names: List[str]
    spawn_z: float
    geom_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @property
    def num_actuators(self) -> int:
        return len(self.actuator_names)


def _limb_children_map(limbs: List[LimbSpec]) -> Dict[str, List[LimbSpec]]:
    children: Dict[str, List[LimbSpec]] = {}
    for limb in limbs:
        children.setdefault(limb.parent_id, []).append(limb)
    return children


def _estimate_branch_drop(
    parent_id: str,
    children_map: Dict[str, List[LimbSpec]],
    cur_z: float,
) -> float:
    min_z = cur_z
    for limb in children_map.get(parent_id, []):
        attach_z = cur_z + float(limb.attach_offset[2])
        tip_z = attach_z - float(limb.length) - float(limb.radius)
        min_z = min(min_z, tip_z)
        min_z = min(min_z, _estimate_branch_drop(limb.limb_id, children_map, attach_z - float(limb.length)))
    return min_z


def estimate_spawn_height(dna: MorphologyDNA) -> float:
    """Computes safe initial torso height so arbitrary limbs rest cleanly above ground."""
    children_map = _limb_children_map(dna.limbs)
    lowest = min(-float(dna.torso_size[2]), _estimate_branch_drop("torso", children_map, 0.0))
    return float(max(0.32, -lowest + 0.08))


def compile_morphology_xml(
    agent_id: str,
    dna_dict: Dict[str, Any],
    spawn_xyz: Tuple[float, float, float],
    yaw_rad: float = 0.0,
) -> Tuple[str, str, CompiledAgentRig]:
    """Builds worldbody XML snippet, actuator XML snippet & metadata for one morphology DNA."""
    dna = MorphologyDNA.model_validate(dna_dict)
    children_map = _limb_children_map(dna.limbs)

    torso_body = f"{agent_id}_torso"
    fj_name = f"{agent_id}_fj"
    tx, ty, tz = dna.torso_size
    cr, cg, cb, ca = dna.color

    joint_names: List[str] = []
    joint_ranges: List[Tuple[float, float]] = []
    actuator_names: List[str] = []
    body_names: List[str] = [torso_body]
    limb_geom_names: List[str] = []
    geom_meta: Dict[str, Dict[str, Any]] = {}
    act_lines: List[str] = []

    def emit_limb(limb: LimbSpec, mirror_sign: float, suffix: str, indent: str) -> List[str]:
        lines: List[str] = []
        ox, oy, oz = limb.attach_offset
        if mirror_sign < 0.0:
            oy = -oy
        ax, ay, az = limb.joint_axis
        if mirror_sign < 0.0:
            ax = -ax
            az = -az
        norm = (ax * ax + ay * ay + az * az) ** 0.5
        if norm < 1e-6:
            ax, ay, az = 0.0, 1.0, 0.0
        else:
            ax, ay, az = ax / norm, ay / norm, az / norm

        b_name = f"{agent_id}_{limb.limb_id}{suffix}"
        j_name = f"{b_name}_j"
        g_name = f"{b_name}_g"
        a_name = f"{b_name}_m"

        body_names.append(b_name)
        joint_names.append(j_name)
        joint_ranges.append((float(limb.joint_range[0]), float(limb.joint_range[1])))
        actuator_names.append(a_name)
        limb_geom_names.append(g_name)

        # Slightly darken secondary segments for clear visual articulation in Three.js
        shade = 0.88 if limb.parent_id == "torso" else 0.72
        limb_rgba = (round(cr * shade, 3), round(cg * shade, 3), round(cb * shade, 3), round(ca, 3))
        geom_meta[g_name] = {
            "category": "limb",
            "team_id": agent_id,
            "is_dynamic": True,
            "label": f"{dna.name} {limb.limb_id}{suffix}",
            "rgba": limb_rgba,
        }

        lines.append(f'{indent}<body name="{b_name}" pos="{ox:.4f} {oy:.4f} {oz:.4f}">')
        lines.append(
            f'{indent}  <joint name="{j_name}" type="hinge" axis="{ax:.4f} {ay:.4f} {az:.4f}" '
            f'limited="true" range="{limb.joint_range[0]:.4f} {limb.joint_range[1]:.4f}" '
            f'damping="{limb.damping:.3f}" armature="0.025"/>'
        )
        lines.append(
            f'{indent}  <geom name="{g_name}" type="capsule" fromto="0 0 0 0 0 {-limb.length:.4f}" '
            f'size="{limb.radius:.4f}" mass="{limb.mass:.3f}" friction="1.15 0.04 0.01" '
            f'rgba="{limb_rgba[0]} {limb_rgba[1]} {limb_rgba[2]} {limb_rgba[3]}" '
            f'group="1" contype="2" conaffinity="1"/>'
        )
        act_lines.append(
            f'    <motor name="{a_name}" joint="{j_name}" gear="{limb.max_torque:.2f}" '
            f'ctrllimited="true" ctrlrange="-1.0 1.0"/>'
        )

        # Recurse into child segments preserving mirror branch
        for child in children_map.get(limb.limb_id, []):
            lines.extend(emit_limb(child, mirror_sign, suffix, indent + "  "))

        lines.append(f"{indent}</body>")
        return lines

    sx, sy, sz = spawn_xyz
    torso_geom = f"{agent_id}_torso_g"
    visor_geom = f"{agent_id}_visor_g"
    geom_meta[torso_geom] = {
        "category": "agent",
        "team_id": agent_id,
        "is_dynamic": True,
        "label": dna.name,
        "rgba": (cr, cg, cb, ca),
    }
    geom_meta[visor_geom] = {
        "category": "agent",
        "team_id": agent_id,
        "is_dynamic": True,
        "label": f"{dna.name} Eye",
        "rgba": (0.95, 0.98, 1.0, 1.0),
    }

    body_lines: List[str] = [
        f'    <body name="{torso_body}" pos="{sx:.4f} {sy:.4f} {sz:.4f}" euler="0 0 {yaw_rad:.4f}">',
        f'      <freejoint name="{fj_name}"/>',
        f'      <geom name="{torso_geom}" type="box" size="{tx:.4f} {ty:.4f} {tz:.4f}" '
        f'mass="{dna.torso_mass:.3f}" friction="0.8 0.02 0.005" '
        f'rgba="{cr:.3f} {cg:.3f} {cb:.3f} {ca:.3f}" group="1" contype="2" conaffinity="1"/>',
        f'      <geom name="{visor_geom}" type="box" pos="{tx + 0.02:.4f} 0 {tz * 0.3:.4f}" '
        f'size="0.04 {ty * 0.55:.4f} {tz * 0.25:.4f}" mass="0.05" '
        f'rgba="0.95 0.98 1.0 1" group="2" contype="0" conaffinity="0"/>',
    ]

    for root_limb in children_map.get("torso", []):
        should_mirror = bool(dna.symmetry and root_limb.mirror_pair and abs(root_limb.attach_offset[1]) > 1e-4)
        if should_mirror:
            body_lines.extend(emit_limb(root_limb, +1.0, "_L", "      "))
            body_lines.extend(emit_limb(root_limb, -1.0, "_R", "      "))
        else:
            body_lines.extend(emit_limb(root_limb, +1.0, "", "      "))

    body_lines.append("    </body>")

    rig = CompiledAgentRig(
        agent_id=agent_id,
        dna=dna.model_dump(),
        torso_body_name=torso_body,
        freejoint_name=fj_name,
        joint_names=joint_names,
        joint_ranges=joint_ranges,
        actuator_names=actuator_names,
        body_names=body_names,
        limb_geom_names=limb_geom_names,
        spawn_z=float(sz),
        geom_meta=geom_meta,
    )
    return "\n".join(body_lines), "\n".join(act_lines), rig