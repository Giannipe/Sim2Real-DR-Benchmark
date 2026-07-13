"""DORAEMON training script.

DORAEMON (ICLR 2024): Domain Randomization via Entropy Maximization
(max entropy distribution under a success-rate constraint + KL trust region).

Notes:
- In the paper, success is typically defined by a return lower bound JLB.
    Here we follow the paper strictly: success is defined by dr_config['J_LB'].
"""

import argparse
import os
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = str(PROJECT_ROOT / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from sim2real_dr.env import *  # register env ids
from sim2real_dr.scripts.train_common import (
    ModelConfig,
    train,
    evaluate_on_env_id,
    plot_learning_curve_from_monitor,
    default_run_id,
    run_log_root,
    run_model_root,
    load_dr_config_auto,
)

ALGO = "ppo"
SEED = 42
TOTAL_TIMESTEPS = 300_000
EVAL_EPISODES = 50


DEFAULT_DORAEMON_CONFIG_HOPPER = {
    "support": {
        "mass": {1: (0.75, 1.25), 2: (0.75, 1.25), 3: (0.75, 1.25), 4: (0.75, 1.25)},
        "friction": {0: (0.75, 1.25), 4: (0.75, 1.25)},
        "damping": {3: (0.75, 1.25), 4: (0.75, 1.25), 5: (0.75, 1.25)},
    },
    "alpha": 0.5,
    "eps_kl": 0.01,
    "K": 50,
    "beta_init": 15.0,
    "J_LB": 1300.0,
}


DEFAULT_DORAEMON_CONFIG_HUMANOID = {
    "support": {
        "mass": {4: (0.8, 1.2), 5: (0.8, 1.2), 6: (0.8, 1.2), 7: (0.8, 1.2), 8: (0.8, 1.2), 9: (0.8, 1.2)},
        "friction": {0: (0.5, 1.5), 8: (0.5, 1.5), 11: (0.5, 1.5)},
        "damping": {9: (0.8, 1.2), 10: (0.8, 1.2), 11: (0.8, 1.2), 12: (0.8, 1.2), 13: (0.8, 1.2), 14: (0.8, 1.2), 15: (0.8, 1.2), 16: (0.8, 1.2)},
    },
    "alpha": 0.5,
    "eps_kl": 0.01,
    "K": 50,
    "beta_init": 15.0,
    "J_LB": 5000.0,
}


def _env_id_for_task(task: str) -> str:
    if task == "humanoid":
        return "CustomHumanoid-source-v0"
    return "CustomHopper-source-v0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hopper", choices=["hopper", "humanoid"])
    ap.add_argument("--dr_config", default=None, help="Optional DR config JSON path (defaults to configs/<task>/doraemon.json)")
    ap.add_argument("--run_id", default=None)
    args = ap.parse_args()

    run_id = args.run_id or default_run_id(prefix=f"doraemon_{args.task}")
    env_id = _env_id_for_task(args.task)
    log_root = run_log_root(args.task, "doraemon", run_id)
    model_dir = run_model_root("doraemon", args.task, run_id)

    os.makedirs(log_root, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    fallback = DEFAULT_DORAEMON_CONFIG_HUMANOID if args.task == "humanoid" else DEFAULT_DORAEMON_CONFIG_HOPPER
    dr_config = load_dr_config_auto(task=args.task, method="doraemon", override_path=args.dr_config, fallback=fallback)

    cfg = ModelConfig(
        algo=ALGO,
        learning_rate=3e-4,
        seed=SEED,
        verbose=1,
        n_steps=2048,
        batch_size=128,
        clip_range=0.2,
        gamma=0.99,
    )

    model = train(
        env_id=env_id,
        log_dir=os.path.join(log_root, "source"),
        total_timesteps=TOTAL_TIMESTEPS,
        model_cfg=cfg,
        dr_method="doraemon",
        dr_config=dr_config,
        save_path=os.path.join(model_dir, f"{ALGO}_doraemon_source.zip"),
    )

    plot_learning_curve_from_monitor(
        os.path.join(log_root, "source"),
        title=f"DORAEMON {ALGO} source",
        save_path=os.path.join(log_root, "doraemon_learning_curve.png"),
    )

    print("\n=== Evaluation on source ===")
    r, s, l = evaluate_on_env_id(
        model,
        env_id,
        EVAL_EPISODES,
        seed=SEED,
        render=True,
        log_dir=os.path.join(log_root, "eval_logs", "source"),
    )
    print(f"source: mean={r:.2f} ± {s:.2f} | len={l:.1f}")


if __name__ == "__main__":
    main()
