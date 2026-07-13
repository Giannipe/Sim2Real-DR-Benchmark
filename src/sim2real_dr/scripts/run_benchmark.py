"""

Train on SOURCE once per seed for a given method, then evaluate on:
- source
- target1..target5 (environments with increasing sim2real gap levels)

Saves results to CSV:
runs/bench/<method>/<algo>_<timesteps>_seeds<seeds>[_<tag>]__<run_id>/results.csv

Training artifacts are stored using the same layout as the standalone train_* scripts:
- logs:   runs/tmp/<task>/<method>/<run_name>/seed_<seed>/...
- models: runs/models/<method>/<task>/<run_name>/seed_<seed>/...

Where <run_name> is:
<algo>_<timesteps>_seeds<seeds>[_<tag>]__<run_id>

Also saves:
- learning curve png (from Monitor logs)
- range evolution csv (from RangeLogCallback) for ADR/UDR/CDR
- doraemon stats csv (from DoraemonLogCallback) for DORAEMON
- adr success history png (already produced by train_common)
- doraemon diagnostics png (already produced by train_common)

Use `make_plots.py` to generate plots/tables from `results.csv`.

Use `--task {hopper,humanoid}` to select which environment family to benchmark.
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from typing import Any, Dict, List, Optional
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]

_SRC_ROOT = str(PROJECT_ROOT / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from sim2real_dr.env import *  # registers env ids
from sim2real_dr.scripts.train_common import (
    ModelConfig,
    train,
    evaluate_on_env_id as evaluate,
    plot_learning_curve_from_monitor,
    default_run_id,
    run_log_root,
    run_model_root,
    default_dr_config_path,
)


def _default_success_return_threshold(task: str) -> float:
    """Return a task-level 'success' return threshold used for method-fair reporting.

    We follow the DORAEMON paper convention: success is defined by a return threshold J_LB.
    For consistency across methods, we use the same threshold for all methods when computing
    success rates during evaluation.
    """

    # Prefer the repository's DORAEMON config when present.
    p = default_dr_config_path(task, "doraemon")
    if p:
        try:
            with open(p, "r") as f:
                cfg = json.load(f)
            v = float(cfg.get("J_LB"))
            return v
        except Exception:
            pass

    # Fallbacks (match env defaults)
    if str(task).lower().strip() == "humanoid":
        return 5000.0
    # Hopper
    return 1300.0



def _default_envs_for_task(task: str) -> tuple[str, List[str]]:
    if task == "humanoid":
        train_env = "CustomHumanoid-source-v0"
        eval_envs = [
            "CustomHumanoid-source-v0",
            "CustomHumanoid-target-T1-v0",
            "CustomHumanoid-target-T2-v0",
            "CustomHumanoid-target-T3-v0",
            "CustomHumanoid-target-T4-v0",
            "CustomHumanoid-target-T5-v0",
        ]
        return train_env, eval_envs

    train_env = "CustomHopper-source-v0"
    eval_envs = [
        "CustomHopper-source-v0",
        "CustomHopper-target-T1-v0",
        "CustomHopper-target-T2-v0",
        "CustomHopper-target-T3-v0",
        "CustomHopper-target-T4-v0",
        "CustomHopper-target-T5-v0",
    ]
    return train_env, eval_envs


def _is_humanoid_env_id(env_id: str) -> bool:
    return "CustomHumanoid" in str(env_id)


# Default DR configs (used when --dr_config is not provided).
DEFAULT_UDR_CONFIG: Dict[str, Any] = {
    "ranges": {
        "mass": {1: (0.75, 1.25), 2: (0.75, 1.25), 3: (0.75, 1.25), 4: (0.75, 1.25)},
        "friction": {0: (0.75, 1.25), 4: (0.75, 1.25)},
        "damping": {3: (0.75, 1.25), 4: (0.75, 1.25), 5: (0.75, 1.25)},
    }
}


def default_dr_config_for(method: str, total_timesteps: int, train_env: str) -> Dict[str, Any]:
    humanoid = _is_humanoid_env_id(train_env)

    if method == "udr":
        if not humanoid:
            return DEFAULT_UDR_CONFIG
        return {
            "ranges": {
                "mass": {4: (0.75, 1.25), 5: (0.75, 1.25), 6: (0.75, 1.25), 7: (0.75, 1.25), 8: (0.75, 1.25), 9: (0.75, 1.25)},
                "friction": {0: (0.75, 1.25), 8: (0.75, 1.25), 11: (0.75, 1.25)},
                "damping": {9: (0.75, 1.25), 10: (0.75, 1.25), 11: (0.75, 1.25), 12: (0.75, 1.25), 13: (0.75, 1.25), 14: (0.75, 1.25), 15: (0.75, 1.25), 16: (0.75, 1.25)},
            }
        }

    if method == "cdr":
        if not humanoid:
            return {
                "w_min": 0.05,
                "w_max": 0.30,
                "total_steps": int(total_timesteps),
                "schedule": "linear",
                "mass_idxs": [1, 2, 3, 4],
                "friction_geom_idxs": [0, 4],
                "damping_dof_idxs": [3, 4, 5],
            }
        return {
            "w_min": 0.05,
            "w_max": 0.30,
            "total_steps": int(total_timesteps),
            "schedule": "linear",
            "mass_idxs": [4, 5, 6, 7, 8, 9],
            "friction_geom_idxs": [0, 8, 11],
            "damping_dof_idxs": [9, 10, 11, 12, 13, 14, 15, 16],
        }

    if method == "adr_simple":
        if not humanoid:
            return {
                "ranges": {
                    "mass": {1: (0.98, 1.02), 2: (0.98, 1.02), 3: (0.98, 1.02), 4: (0.98, 1.02)},
                    "friction": {0: (0.98, 1.02), 4: (0.98, 1.02)},
                    "damping": {3: (0.98, 1.02), 4: (0.98, 1.02), 5: (0.98, 1.02)},
                },
                "expand_step": 0.02,
                "shrink_step": 0.02,
                "clip_low": 0.70,
                "clip_high": 1.30,
                "min_width": 0.02,
                "w_survival": 0.5,
                "ret_scale": 1000.0,
                "success_threshold": 0.75,
            }
        return {
            "ranges": {
                "mass": {4: (0.98, 1.02), 5: (0.98, 1.02), 6: (0.98, 1.02), 7: (0.98, 1.02), 8: (0.98, 1.02), 9: (0.98, 1.02)},
                "friction": {0: (0.98, 1.02), 8: (0.98, 1.02), 11: (0.98, 1.02)},
                "damping": {9: (0.98, 1.02), 10: (0.98, 1.02), 11: (0.98, 1.02), 12: (0.98, 1.02), 13: (0.98, 1.02), 14: (0.98, 1.02), 15: (0.98, 1.02), 16: (0.98, 1.02)},
            },
            "expand_step": 0.02,
            "shrink_step": 0.02,
            "clip_low": 0.70,
            "clip_high": 1.30,
            "min_width": 0.02,
            "w_survival": 0.5,
            "ret_scale": 1000.0,
            "success_threshold": 0.75,
            "horizon": 1000,
        }

    if method == "adr_paper":
        if not humanoid:
            return {
                "ranges": {
                    "mass": {1: (0.98, 1.02), 2: (0.98, 1.02), 3: (0.98, 1.02), 4: (0.98, 1.02)},
                    "friction": {0: (0.98, 1.02), 4: (0.98, 1.02)},
                    "damping": {3: (0.98, 1.02), 4: (0.98, 1.02), 5: (0.98, 1.02)},
                },
                "pb": 0.40,
                "buffer_size": 5,
                "tL": 0.55,
                "tH": 0.75,
                "delta": 0.02,
                "clip_low": 0.70,
                "clip_high": 1.30,
                "min_width": 0.02,
                "w_survival": 0.3,
                "ret_scale": 1000.0,
            }
        return {
            "ranges": {
                "mass": {4: (0.98, 1.02), 5: (0.98, 1.02), 6: (0.98, 1.02), 7: (0.98, 1.02), 8: (0.98, 1.02), 9: (0.98, 1.02)},
                "friction": {0: (0.98, 1.02), 8: (0.98, 1.02), 11: (0.98, 1.02)},
                "damping": {9: (0.98, 1.02), 10: (0.98, 1.02), 11: (0.98, 1.02), 12: (0.98, 1.02), 13: (0.98, 1.02), 14: (0.98, 1.02), 15: (0.98, 1.02), 16: (0.98, 1.02)},
            },
            "pb": 0.40,
            "buffer_size": 5,
            "tL": 0.55,
            "tH": 0.75,
            "delta": 0.02,
            "clip_low": 0.70,
            "clip_high": 1.30,
            "min_width": 0.02,
            "w_survival": 0.3,
            "ret_scale": 1000.0,
            "horizon": 1000,
        }

    if method == "doraemon":
        # Defaults matching DORAEMON paper logic
        # For Hopper:
        if not humanoid:
            return {
                "support": {
                    "mass": {1: (0.75, 1.25), 2: (0.75, 1.25), 3: (0.75, 1.25), 4: (0.75, 1.25)},
                    "friction": {0: (0.75, 1.25), 4: (0.75, 1.25)},
                    "damping": {3: (0.75, 1.25), 4: (0.75, 1.25), 5: (0.75, 1.25)},
                },
                "alpha": 0.5,
                "eps_kl": 0.01,
                "K": 50,
                "beta_init": 15.0,
                "J_LB": 1300.0
            }
        # For Humanoid:
        return {
            "support": {
                "mass": {4: (0.8, 1.2), 5: (0.8, 1.2), 6: (0.8, 1.2), 7: (0.8, 1.2), 8: (0.8, 1.2), 9: (0.8, 1.2)},
                "friction": {0: (0.5, 1.5), 8: (0.5, 1.5), 11: (0.5, 1.5)},
                "damping": {9: (0.8, 1.2), 10: (0.8, 1.2), 11: (0.8, 1.2), 12: (0.8, 1.2), 13: (0.8, 1.2), 14: (0.8, 1.2), 15: (0.8, 1.2), 16: (0.8, 1.2)},
            },
            "alpha": 0.5,
            "eps_kl": 0.01,
            "K": 50,
            "beta_init": 15.0,
            "J_LB": 5000.0
        }

    return {}


DEFAULT_EVAL_ENVS = [
    "CustomHopper-source-v0",
    "CustomHopper-target-T1-v0",
    "CustomHopper-target-T2-v0",
    "CustomHopper-target-T3-v0",
    "CustomHopper-target-T4-v0",
    "CustomHopper-target-T5-v0",
]


def parse_eval_envs(s: str) -> List[str]:
    items = [x.strip() for x in s.split(",") if x.strip()]
    return items


def load_dr_config(path: Optional[str]) -> Dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r") as f:
        return json.load(f)


def default_dr_config_path(task: str, method: str) -> str | None:
    """Return default JSON config path for (task, method) if it exists."""
    candidate = PROJECT_ROOT / "configs" / str(task) / f"{method}.json"
    if candidate.exists():
        return str(candidate)
    return None


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        default="hopper",
        choices=["hopper", "humanoid"],
        help="Select which environment family to benchmark.",
    )
    parser.add_argument("--method", type=str, required=True,
                        choices=["no_dr", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"],
                        help="Which method to benchmark.")
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval_episodes", type=int, default=30)

    parser.add_argument("--train_env", type=str, default=None,
                        help="Gym env id for training. Defaults depend on --task.")
    parser.add_argument("--eval_envs", type=str, default=None,
                        help="Comma-separated list of env ids to evaluate on.")
    parser.add_argument("--dr_config", type=str, default=None,
                        help="Path to JSON dr_config. Passed verbatim to env.set_dr().")

    parser.add_argument(
        "--bench_root",
        "--outdir",
        dest="bench_root",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "bench"),
        help="Root folder for benchmark outputs (CSV/plots/report live under runs/bench).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help=(
            "Optional run tag used in the output folder name. "
            "If omitted, no extra suffix is added. "
            "Parallel runs with different methods are safe because each method writes to its own subfolder; "
            "for multiple runs of the SAME method+hyperparams, use different --tag values (or --overwrite)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, allow writing into an existing output folder (may overwrite results.csv).",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help=(
            "Optional unique run identifier appended to the output folder name. "
            "If omitted, a unique value is generated to avoid collisions across concurrent runs."
        ),
    )
    parser.add_argument("--range_log_freq", type=int, default=10_000)

    # Paper-style metric: define 'success' as return >= J_LB (shared across methods)
    parser.add_argument(
        "--success_return_threshold",
        type=float,
        default=None,
        help=(
            "Return threshold used to compute evaluation success rates (success = return >= threshold). "
            "Defaults to configs/<task>/doraemon.json:J_LB when available, else a task fallback."
        ),
    )

    # model hyperparams
    # NOTE: we set defaults after parsing so we can choose task-specific presets
    # (Humanoid PPO typically needs different settings than Hopper).
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--n_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--clip_range", type=float, default=None)

    # Parse args first, then choose task-specific defaults ONLY when the user did not
    # explicitly provide a value on the CLI.
    args = parser.parse_args()

    # Default presets
    HOPPER_PPO_DEFAULTS = {"lr": 3e-4, "gamma": 0.99, "n_steps": 2048, "batch_size": 128, "clip_range": 0.2}
    # Humanoid is harder; PPO is more stable with longer rollouts and slightly higher gamma.
    HUMANOID_PPO_DEFAULTS = {"lr": 3e-4, "gamma": 0.99, "n_steps": 8192, "batch_size": 512, "clip_range": 0.2}

    if str(args.algo).lower() == "ppo":
        preset = HUMANOID_PPO_DEFAULTS if str(args.task).lower() == "humanoid" else HOPPER_PPO_DEFAULTS
        for k, v in preset.items():
            if getattr(args, k) is None:
                setattr(args, k, v)
    else:
        # Keep a sensible global default for non-PPO algos if user didn't pass anything.
        if args.lr is None:
            args.lr = 3e-4
        if args.gamma is None:
            args.gamma = 0.99
        if args.n_steps is None:
            args.n_steps = 2048
        if args.batch_size is None:
            args.batch_size = 128
        if args.clip_range is None:
            args.clip_range = 0.2

    print(
        f"[HP] task={args.task} algo={args.algo} | lr={args.lr} gamma={args.gamma} "
        f"n_steps={args.n_steps} batch_size={args.batch_size} clip_range={args.clip_range}"
    )

    if args.run_id is None:
        args.run_id = default_run_id(prefix=f"{args.method}_{args.task}")

    if args.train_env is None or args.eval_envs is None:
        default_train_env, default_eval_envs = _default_envs_for_task(args.task)
        if args.train_env is None:
            args.train_env = default_train_env
        if args.eval_envs is None:
            eval_envs = default_eval_envs
        else:
            eval_envs = parse_eval_envs(args.eval_envs)
    else:
        eval_envs = parse_eval_envs(args.eval_envs)
    dr_config = load_dr_config(args.dr_config)

    success_thr = (
        float(args.success_return_threshold)
        if args.success_return_threshold is not None
        else _default_success_return_threshold(args.task)
    )

    # Map method name to env DR method
    if args.method == "no_dr":
        dr_method = "none"
        dr_config = {}
    elif args.method == "udr":
        dr_method = "udr"
    elif args.method == "cdr":
        dr_method = "cdr"
    elif args.method == "adr_simple":
        dr_method = "adr_simple"
    elif args.method == "adr_paper":
        dr_method = "adr_paper"
    elif args.method == "doraemon":
        dr_method = "doraemon"
    else:
        raise ValueError("Unknown method")

    # If no config file is provided, prefer the repository defaults under configs/<task>/<method>.json.
    # Fall back to built-in defaults only when the file is missing.
    if args.method != "no_dr" and args.dr_config is None:
        default_path = default_dr_config_path(args.task, dr_method)
        if default_path is not None:
            dr_config = load_dr_config(default_path)
        else:
            dr_config = default_dr_config_for(dr_method, total_timesteps=args.timesteps, train_env=args.train_env)

    # Keep CDR schedule consistent with the actual training length.
    # This avoids accidentally using stale total_steps values from JSON templates.
    if dr_method == "cdr":
        dr_config = dict(dr_config)
        dr_config["total_steps"] = int(args.timesteps)

    run_name = f"{args.algo}_{args.timesteps}_seeds{args.seeds}"
    if args.tag:
        run_name = f"{run_name}_{args.tag}"
    if args.run_id:
        run_name = f"{run_name}__{args.run_id}"
    out_root = os.path.join(args.bench_root, args.method, run_name)
    if os.path.exists(out_root) and not args.overwrite:
        raise FileExistsError(
            f"Output folder already exists: {out_root}. "
            "Pass a different --run_id/--tag, or use --overwrite to reuse it."
        )
    ensure_dir(out_root)

    results_csv = os.path.join(out_root, "results.csv")

    # Save meta-info
    with open(os.path.join(out_root, "meta.json"), "w") as f:
        json.dump(
            {
                "method": args.method,
                "dr_method": dr_method,
                "algo": args.algo,
                "tag": args.tag,
                "run_id": args.run_id,
                "timesteps": args.timesteps,
                "seeds": args.seeds,
                "eval_episodes": args.eval_episodes,
                "train_env": args.train_env,
                "eval_envs": eval_envs,
                "dr_config": dr_config,
                "range_log_freq": args.range_log_freq,
                "success_return_threshold": success_thr,
                "model_hyperparams": {
                    # keep these identical across methods for fair comparison
                    "lr": args.lr,
                    "gamma": args.gamma,
                    "n_steps": args.n_steps,
                    "batch_size": args.batch_size,
                    "clip_range": args.clip_range,
                },
            },
            f,
            indent=2,
            sort_keys=True,
        )

    # Prepare CSV header
    import csv
    fieldnames = [
        "method",
        "dr_method",
        "algo",
        "seed",
        "train_env",
        "eval_env",
        "gap_level",
        "timesteps",
        "eval_episodes",
        "success_return_threshold",
        "mean_return",
        "std_return",
        "median_return",
        "success_rate",
        "mean_ep_len",
        "model_path",
        "log_dir",
        "range_log_csv",
        "doraemon_log_csv",
    ]
    with open(results_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

    # Run seeds
    for k in range(args.seeds):
        seed = 1000 + k  # deterministic seed list, not random

        # Bench folder keeps the benchmark CSV/plots; training artifacts go to the shared layout.
        seed_dir = os.path.join(out_root, f"seed_{seed}")
        ensure_dir(seed_dir)

        run_name_for_artifacts = run_name
        artifacts_root = os.path.join(run_log_root(args.task, args.method, run_name_for_artifacts), f"seed_{seed}")
        train_log_dir = os.path.join(artifacts_root, "source")
        eval_log_dir = os.path.join(artifacts_root, "eval_logs")
        model_dir = os.path.join(run_model_root(args.method, args.task, run_name_for_artifacts), f"seed_{seed}")
        ensure_dir(train_log_dir)
        ensure_dir(eval_log_dir)
        ensure_dir(model_dir)

        model_path = os.path.join(model_dir, f"{args.algo}_{args.method}_source.zip")
        range_log_csv = os.path.join(artifacts_root, "range_evolution.csv")
        doraemon_log_csv = os.path.join(artifacts_root, "doraemon_stats.csv") if dr_method == "doraemon" else None

        cfg = ModelConfig(
            algo=args.algo,
            learning_rate=args.lr,
            seed=seed,
            verbose=1,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            clip_range=args.clip_range,
            gamma=args.gamma,
        )

        print("\n====================================================")
        print(f"[BENCH] method={args.method} seed={seed} train_env={args.train_env}")
        print(f"[BENCH] dr_method={dr_method} dr_config_keys={list(dr_config.keys())}")
        print("====================================================\n")

        # Train once per seed on source
        model = train(
            env_id=args.train_env,
            log_dir=train_log_dir,
            total_timesteps=args.timesteps,
            model_cfg=cfg,
            dr_method=dr_method,
            dr_config=dr_config,
            save_path=model_path,
            range_log_csv=range_log_csv if dr_method != "none" else None,
            range_log_freq_steps=args.range_log_freq,
            doraemon_log_csv=doraemon_log_csv,
        )

        # Learning curve plot (Monitor)
        plot_learning_curve_from_monitor(
            train_log_dir,
            title=f"{args.method} {args.algo} seed={seed}",
            save_path=os.path.join(seed_dir, "learning_curve.png"),
        )

        # Evaluate across envs
        for env_id in eval_envs:
            gap = 0
            if "target-T" in env_id:
                try:
                    gap = int(env_id.split("target-T")[1].split("-v0")[0])
                except Exception:
                    gap = 0


            mean_r, std_r, mean_len, ep_rewards, _ep_lens = evaluate(
                model=model,
                env_id=env_id,
                n_eval_episodes=args.eval_episodes,
                seed=seed,
                deterministic=True,
                render=False,
                log_dir=eval_log_dir,
                return_episode_rewards=True,
            )

            ep_rewards_arr = np.asarray(ep_rewards, dtype=float)
            median_r = float(np.median(ep_rewards_arr)) if ep_rewards_arr.size else float("nan")
            success_rate = float(np.mean(ep_rewards_arr >= success_thr)) if ep_rewards_arr.size else float("nan")

            row = {
                "method": args.method,
                "dr_method": dr_method,
                "algo": args.algo,
                "seed": seed,
                "train_env": args.train_env,
                "eval_env": env_id,
                "gap_level": gap,
                "timesteps": args.timesteps,
                "eval_episodes": args.eval_episodes,
                "success_return_threshold": float(success_thr),
                "mean_return": float(mean_r),
                "std_return": float(std_r),
                "median_return": float(median_r),
                "success_rate": float(success_rate),
                "mean_ep_len": float(mean_len),
                "model_path": model_path,
                "log_dir": train_log_dir,
                "range_log_csv": range_log_csv if dr_method != "none" else "",
                "doraemon_log_csv": doraemon_log_csv if doraemon_log_csv else "",
            }

            with open(results_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writerow(row)

            print(f"[EVAL] seed={seed} env={env_id} gap={gap} return={mean_r:.1f}±{std_r:.1f} len={mean_len:.1f}")

    print("\n[DONE] Results saved to:", results_csv)
    print("[NEXT] Make plots with:")
    print(
        f"   {sys.executable} -m sim2real_dr.scripts.plotting.make_plots --results {results_csv} --outdir {os.path.join(out_root, 'report')}"
    )

if __name__ == "__main__":
    main()
