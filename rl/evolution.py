"""Morphology DNA mutator, procedural creature factory & Population-Based Training."""

from __future__ import annotations

import copy
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from core.config import EvolutionConfig, LimbSpec, MorphologyDNA


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def create_random_morphology(
    dna_id: Optional[str] = None,
    name: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
    symmetry_prob: float = 0.55,
) -> Dict[str, Any]:
    """Generates a valid, physically grounded articulated body DNA."""
    gen = rng if rng is not None else np.random.default_rng()
    sym = bool(gen.random() < symmetry_prob)
    uid = dna_id or f"creature_{uuid.uuid4().hex[:6]}"
    label = name or (f"Sym-{uid[-4:]}" if sym else f"Asym-{uid[-4:]}")

    tx = _clamp(float(gen.uniform(0.18, 0.38)), 0.12, 0.6)
    ty = _clamp(float(gen.uniform(0.15, 0.28)), 0.12, 0.6)
    tz = _clamp(float(gen.uniform(0.12, 0.24)), 0.10, 0.5)
    t_mass = _clamp(float(gen.uniform(4.5, 9.0)), 2.0, 20.0)
    color = (
        round(float(gen.uniform(0.18, 0.96)), 3),
        round(float(gen.uniform(0.22, 0.92)), 3),
        round(float(gen.uniform(0.25, 0.96)), 3),
        1.0,
    )

    limbs: List[Dict[str, Any]] = []
    num_roots = int(gen.integers(2, 5))
    for i in range(num_roots):
        if sym:
            x_off = float(gen.uniform(-tx * 0.8, tx * 0.8))
            y_off = float(gen.uniform(ty * 0.65, ty + 0.04))
            z_off = float(gen.uniform(-tz * 0.75, 0.0))
            mirror = True
        else:
            angle = (2.0 * np.pi * i / num_roots) + float(gen.uniform(-0.35, 0.35))
            x_off = float(np.cos(angle) * tx * 0.9)
            y_off = float(np.sin(angle) * ty * 0.9)
            z_off = float(gen.uniform(-tz * 0.7, 0.0))
            mirror = False

        length = float(gen.uniform(0.28, 0.52))
        radius = float(gen.uniform(0.04, 0.07))
        mass = float(gen.uniform(0.8, 1.8))
        torque = float(gen.uniform(32.0, 62.0))
        damping = float(gen.uniform(0.9, 2.2))
        root_id = f"leg_{i}_u"
        axis = (0.0, 1.0, 0.0) if sym else (round(float(gen.uniform(-0.5, 0.5)), 3), 1.0, 0.0)
        limbs.append(
            LimbSpec(
                limb_id=root_id,
                parent_id="torso",
                attach_offset=(round(x_off, 3), round(y_off, 3), round(z_off, 3)),
                length=round(length, 3),
                radius=round(radius, 3),
                mass=round(mass, 3),
                joint_axis=axis,
                joint_range=(-1.25, 1.25),
                max_torque=round(torque, 2),
                damping=round(damping, 2),
                mirror_pair=mirror,
            ).model_dump()
        )
        if gen.random() < 0.75:
            limbs.append(
                LimbSpec(
                    limb_id=f"leg_{i}_l",
                    parent_id=root_id,
                    attach_offset=(0.0, 0.0, round(-length, 3)),
                    length=round(float(gen.uniform(0.24, 0.44)), 3),
                    radius=round(max(0.025, radius * 0.82), 3),
                    mass=round(max(0.4, mass * 0.72), 3),
                    joint_axis=(0.0, 1.0, 0.0),
                    joint_range=(-1.45, 0.45),
                    max_torque=round(torque * 0.82, 2),
                    damping=round(damping * 0.9, 2),
                    mirror_pair=mirror,
                ).model_dump()
            )

    dna = MorphologyDNA(
        dna_id=uid,
        name=label,
        torso_size=(round(tx, 3), round(ty, 3), round(tz, 3)),
        torso_mass=round(t_mass, 2),
        color=color,
        symmetry=sym,
        limbs=[LimbSpec.model_validate(l) for l in limbs],
    )
    return dna.model_dump()


def mutate_morphology(
    parent_dna: Dict[str, Any],
    mutation_rate: float = 0.25,
    rng: Optional[np.random.Generator] = None,
    generation: int = 1,
) -> Dict[str, Any]:
    """Mutates torso proportions, limb parameters and joint properties cleanly."""
    gen = rng if rng is not None else np.random.default_rng()
    data = copy.deepcopy(parent_dna)
    base_id = str(data.get("dna_id", "morph")).split("_g")[0]
    data["dna_id"] = f"{base_id}_g{generation}_{uuid.uuid4().hex[:4]}"
    data["name"] = f"{str(data.get('name', 'Body')).split(' G')[0]} G{generation}"

    ts = list(data["torso_size"])
    for idx in range(3):
        if gen.random() < mutation_rate:
            ts[idx] = round(_clamp(ts[idx] + float(gen.normal(0.0, 0.03)), 0.12, 0.55), 3)
    data["torso_size"] = tuple(ts)
    if gen.random() < mutation_rate:
        data["torso_mass"] = round(_clamp(data["torso_mass"] + float(gen.normal(0.0, 0.8)), 2.0, 20.0), 2)

    col = list(data.get("color", [0.2, 0.8, 0.65, 1.0]))
    for idx in range(3):
        if gen.random() < 0.35:
            col[idx] = round(_clamp(col[idx] + float(gen.normal(0.0, 0.06)), 0.12, 0.98), 3)
    data["color"] = tuple(col)

    for limb in data["limbs"]:
        if gen.random() < mutation_rate:
            limb["length"] = round(_clamp(limb["length"] + float(gen.normal(0.0, 0.045)), 0.14, 0.85), 3)
        if gen.random() < mutation_rate:
            limb["radius"] = round(_clamp(limb["radius"] + float(gen.normal(0.0, 0.008)), 0.025, 0.12), 3)
        if gen.random() < mutation_rate:
            limb["mass"] = round(_clamp(limb["mass"] + float(gen.normal(0.0, 0.18)), 0.25, 5.0), 3)
        if gen.random() < mutation_rate:
            limb["max_torque"] = round(
                _clamp(limb["max_torque"] + float(gen.normal(0.0, 6.0)), 12.0, 140.0), 2
            )
        if gen.random() < mutation_rate:
            limb["damping"] = round(_clamp(limb["damping"] + float(gen.normal(0.0, 0.25)), 0.25, 8.0), 2)
        if gen.random() < mutation_rate * 0.5 and limb["parent_id"] == "torso":
            off = list(limb["attach_offset"])
            off[0] = round(_clamp(off[0] + float(gen.normal(0.0, 0.04)), -0.45, 0.45), 3)
            off[1] = round(_clamp(off[1] + float(gen.normal(0.0, 0.04)), -0.45, 0.45), 3)
            limb["attach_offset"] = tuple(off)

    limb_map = {l["limb_id"]: l for l in data["limbs"]}
    for limb in data["limbs"]:
        pid = limb["parent_id"]
        if pid != "torso" and pid in limb_map:
            p_len = limb_map[pid]["length"]
            off = list(limb["attach_offset"])
            off[2] = round(-p_len, 3)
            limb["attach_offset"] = tuple(off)

    return MorphologyDNA.model_validate(data).model_dump()


def mutate_policy_weights(
    weights_cpu: Dict[str, torch.Tensor],
    sigma: float,
    rng: np.random.Generator,
) -> Dict[str, torch.Tensor]:
    """Applies small isotropic Gaussian perturbation for hybrid RL+ES exploration."""
    mutated: Dict[str, torch.Tensor] = {}
    for k, tensor in weights_cpu.items():
        if tensor.is_floating_point():
            noise = torch.as_tensor(
                rng.normal(0.0, sigma, size=tuple(tensor.shape)),
                dtype=tensor.dtype,
            )
            mutated[k] = tensor.detach().cpu() + noise
        else:
            mutated[k] = tensor.detach().cpu().clone()
    return mutated


class PopulationEvolutionManager:
    """Tracks generation fitness and executes PBT / evolutionary selection cycles."""

    def __init__(self, cfg: EvolutionConfig) -> None:
        self.cfg = cfg.model_copy(deep=True)
        self.generation = 0
        self.fitness_history: Dict[str, List[float]] = {}
        self.best_records: List[Dict[str, Any]] = []

    def record_fitness(self, policy_group: str, score: float) -> None:
        hist = self.fitness_history.setdefault(policy_group, [])
        hist.append(float(score))
        if len(hist) > 64:
            del hist[:-64]

    def mean_fitness(self, policy_group: str) -> float:
        hist = self.fitness_history.get(policy_group, [])
        return float(np.mean(hist)) if hist else 0.0

    def step_generation(
        self,
        trainers: Dict[str, Any],
        rng: np.random.Generator,
    ) -> Optional[Dict[str, Any]]:
        """Runs one PBT-style exploit/explore step across compatible policy groups."""
        if not self.cfg.enabled or len(trainers) < 2:
            return None

        buckets: Dict[str, List[str]] = {}
        for name, tr in trainers.items():
            sig_key = repr(tr.spec_signature())
            buckets.setdefault(sig_key, []).append(name)

        events: List[Dict[str, Any]] = []
        for _sig, names in buckets.items():
            if len(names) < 2:
                continue
            ranked = sorted(names, key=lambda n: self.mean_fitness(n), reverse=True)
            elite_count = max(1, min(self.cfg.elitism_count, len(ranked) - 1))
            elites = ranked[:elite_count]
            weak = ranked[-elite_count:]
            for w_name in weak:
                donor_name = str(rng.choice(elites))
                donor = trainers[donor_name]
                target = trainers[w_name]
                if self.mean_fitness(donor_name) <= self.mean_fitness(w_name) + 1e-4:
                    continue
                new_weights = mutate_policy_weights(
                    donor.export_weights_cpu(), sigma=self.cfg.mutation_sigma, rng=rng
                )
                target.load_weights_cpu(new_weights)
                target.generation = max(target.generation, donor.generation) + 1
                if rng.random() < self.cfg.hyperparam_perturb_rate:
                    target.set_learning_rate_multiplier(float(rng.choice([0.8, 1.25])))
                    target.set_entropy_multiplier(float(rng.choice([0.8, 1.25])))
                events.append(
                    {
                        "replaced": w_name,
                        "donor": donor_name,
                        "donor_fitness": round(self.mean_fitness(donor_name), 3),
                        "old_fitness": round(self.mean_fitness(w_name), 3),
                        "new_generation": target.generation,
                    }
                )
                self.fitness_history[w_name] = []

        if events:
            self.generation += 1
            rec = {"generation": self.generation, "events": events}
            self.best_records.append(rec)
            if len(self.best_records) > 50:
                del self.best_records[:-50]
            return rec
        return None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation,
            "fitness_history": {k: list(v) for k, v in self.fitness_history.items()},
            "best_records": list(self.best_records),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.generation = int(state.get("generation", 0))
        self.fitness_history = {k: list(v) for k, v in state.get("fitness_history", {}).items()}
        self.best_records = list(state.get("best_records", []))