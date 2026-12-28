"""End-to-end automated verification across core, all environments, RL & persistence."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import ConfigManager
from core.metrics import MetricsHub
from core.plugin_registry import REGISTRY
from core.storage import SandboxDatabase
from rl.checkpoint import CheckpointManager
from rl.evolution import create_random_morphology, mutate_morphology
from rl.trainer_engine import TrainingEngine


def run_smoke_test() -> None:
    print("[1/5] Discovering plugins ...")
    REGISTRY.discover_plugins()
    names = [p["env_name"] for p in REGISTRY.list_plugins()]
    print("      Found:", names)
    for required in ("hide_and_seek", "squid_game", "board_chess", "board_battleship"):
        assert required in names, f"Missing plugin: {required}"

    print("[2/5] Verifying zero-cheating contracts & render frames for all 4 modules ...")
    cm = ConfigManager(ROOT)
    for env_name in ("hide_and_seek", "squid_game", "board_chess", "board_battleship"):
        env = REGISTRY.create(env_name, config=cm.get_scenario_dict(env_name), seed=123)
        obs, _ = env.reset(seed=123)
        env.validate_zero_cheating_contract(obs)
        acts = {
            aid: env.get_action_spec(aid).sample(env.rng, obs[aid].action_mask)
            for aid in obs
        }
        res = env.step(acts)
        frame = env.build_render_frame()
        d = frame.to_dict()
        assert isinstance(d, dict) and "env_name" in d
        env.close()
        print(f"      [OK] {env_name:18s} | agents={list(obs.keys())} | step_rewards={ {k: round(v, 3) for k, v in res.rewards.items()} }")

    print("[3/5] Verifying Morphology DNA generator & mutator ...")
    dna = create_random_morphology()
    mut = mutate_morphology(dna, mutation_rate=0.5)
    assert mut["dna_id"] != dna["dna_id"]
    print(f"      [OK] Generated '{dna['name']}' -> mutated '{mut['name']}'")

    print("[4/5] Verifying TrainingEngine + PPO + Atomic Checkpoint Resume ...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="marl_smoke_"))
    try:
        db = SandboxDatabase(tmp_dir / "smoke.db")
        metrics = MetricsHub(db=db, flush_interval_sec=0.5)
        ckpt_mgr = CheckpointManager(tmp_dir / "ckpts", db=db)
        cm.update_global({"ppo": {"rollout_steps": 16, "num_epochs": 2, "num_minibatches": 2}}, persist=False)

        engine = TrainingEngine(cm, db, metrics, ckpt_mgr)
        engine.initialize_env("hide_and_seek", num_workers=1, auto_resume=False)
        for _ in range(18):
            engine._execute_one_decision_step()
        steps_before = engine.total_steps
        assert steps_before == 18

        saved = engine.save_checkpoint(tag="smoke", is_auto=False)
        for _ in range(6):
            engine._execute_one_decision_step()
        assert engine.total_steps == 24

        restored = engine.load_checkpoint(saved["checkpoint_id"])
        assert restored["total_steps"] == steps_before == 18
        print(f"      [OK] PPO updated & checkpoint resumed identically at step {engine.total_steps}")

        print("[5/5] Verifying live environment switch to Self-Play Chess ...")
        engine.initialize_env("board_chess", num_workers=1, auto_resume=False)
        for _ in range(10):
            engine._execute_one_decision_step()
        frame = engine.get_live_frame_dict()
        assert frame is not None and frame["board_state"]["game_type"] == "chess"
        engine.shutdown(save_on_exit=False)
        db.close()
        print("      [OK] Chess switch & render snapshot verified!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\n=== ALL SMOKE TESTS PASSED SUCCESSFULLY ===")


if __name__ == "__main__":
    run_smoke_test()