"""run_pipeline.py

Run the full didactic pipeline in one command:
no_dr → udr → cdr → adr_simple → adr_paper → doraemon

It:
1) runs `run_benchmark.py` for each method with the same PPO hyperparameters
2) runs `make_plots.py` for each method run
3) runs `pipeline_report.py` to generate a merged comparison report
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import datetime
import secrets
from typing import Dict, List, Optional
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _default_run_id(prefix: str | None) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    pid = os.getpid()
    rnd = secrets.token_hex(2)
    if prefix:
        return f"{prefix}_{ts}_{pid}_{rnd}"
    return f"{ts}_{pid}_{rnd}"


METHODS_ORDER = ["no_dr", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"]


def _default_envs_for_task(task: str) -> tuple[str, str]:
    if task == "humanoid":
        train_env = "CustomHumanoid-source-v0"
        eval_envs = ",".join(
            [
                "CustomHumanoid-source-v0",
                "CustomHumanoid-target-T1-v0",
                "CustomHumanoid-target-T2-v0",
                "CustomHumanoid-target-T3-v0",
                "CustomHumanoid-target-T4-v0",
                "CustomHumanoid-target-T5-v0",
            ]
        )
        return train_env, eval_envs

    # default: hopper
    train_env = "CustomHopper-source-v0"
    eval_envs = ",".join(
        [
            "CustomHopper-source-v0",
            "CustomHopper-target-T1-v0",
            "CustomHopper-target-T2-v0",
            "CustomHopper-target-T3-v0",
            "CustomHopper-target-T4-v0",
            "CustomHopper-target-T5-v0",
        ]
    )
    return train_env, eval_envs


def _resolve_dr_config_path(path: str, task: str) -> str:
    # If user already passed an existing path, keep it.
    if os.path.exists(path):
        return path

    base = os.path.basename(path)
    if base.endswith(".json"):
        # Prefer task-specific configs when task is given.
        candidate_task = str(PROJECT_ROOT / "configs" / task / base)
        if os.path.exists(candidate_task):
            return candidate_task
        # Fallback to legacy flat configs/
        candidate = str(PROJECT_ROOT / "configs" / base)
        if os.path.exists(candidate):
            return candidate

    return path


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _run(cmd: List[str]) -> None:
    print("\n[CMD]", " ".join(cmd), flush=True)
    env = os.environ.copy()
    src_root = str(PROJECT_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    if existing:
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = src_root
    subprocess.run(cmd, check=True, env=env)


def _parse_kv_list(items: List[str], *, task: Optional[str] = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for it in items:
        if "=" in it:
            k, v = it.split("=", 1)
            out[k.strip()] = v.strip()
            continue

        # Shorthand support: allow passing just a filename like "udr.json".
        # We infer the method from the basename (without .json) and, if needed,
        # try resolving it under ./configs/.
        base = os.path.basename(it.strip())
        if base.endswith(".json"):
            method = base[: -len(".json")].strip()
            if method:
                # Prefer the provided path if it exists, else try ./configs/<file>.
                candidate = it.strip()
                if not os.path.exists(candidate):
                    # If a task is provided, first look under configs/<task>/<file>.
                    if task:
                        candidate_task = os.path.join("configs", task, base)
                        if os.path.exists(candidate_task):
                            candidate = candidate_task
                    if not os.path.exists(candidate):
                        candidate2 = os.path.join("configs", base)
                        if os.path.exists(candidate2):
                            candidate = candidate2
                out[method] = candidate
                continue

        raise ValueError(
            f"Invalid value '{it}', expected 'method=path.json' or a filename like 'udr.json'"
        )
    return out


def _run_name(algo: str, timesteps: int, seeds: int, tag: str | None, run_id: str | None) -> str:
    name = f"{algo}_{timesteps}_seeds{seeds}"
    if tag:
        name = f"{name}_{tag}"
    if run_id:
        name = f"{name}__{run_id}"
    return name


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--task",
        default="hopper",
        choices=["hopper", "humanoid"],
        help="Select which environment family to run end-to-end.",
    )

    # Core experiment settings
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--seeds", type=int, default=7)
    ap.add_argument("--eval_episodes", type=int, default=40)

    ap.add_argument("--train_env", default=None, help="Gym env id for training. Defaults depend on --task.")
    ap.add_argument(
        "--eval_envs",
        default=None,
        help="Comma-separated list of env ids to evaluate on.",
    )

    # PPO hyperparams
    # NOTE: defaults are selected after parsing so we can use a Humanoid-specific PPO preset.
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--n_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--clip_range", type=float, default=None)

    # Logging
    ap.add_argument("--range_log_freq", type=int, default=10_000)

    # DR config overrides
    ap.add_argument(
        "--dr_config",
        default=None,
        help=(
            "Optional global DR config JSON path forwarded to run_benchmark.py for DR methods. "
            "Per-method overrides via --method_dr_config take precedence."
        ),
    )
    ap.add_argument(
        "--method_dr_config",
        action="append",
        default=[],
        help=(
            "Optional per-method DR config override: method=/path/to/config.json. "
            "Example: --method_dr_config adr_paper=./configs/adr_paper.json"
        ),
    )

    # Output control
    ap.add_argument(
        "--bench_root",
        default=str(PROJECT_ROOT / "runs" / "bench"),
        help="Root folder for benchmark outputs",
    )
    ap.add_argument(
        "--run_id",
        default=None,
        help=(
            "Optional unique id appended to all per-method run folders. "
            "If omitted, a unique value is generated (recommended for concurrent runs)."
        ),
    )
    ap.add_argument(
        "--tag",
        default=None,
        help="Optional tag applied to ALL methods (appended to run folder name).",
    )
    ap.add_argument(
        "--method_tag",
        action="append",
        default=[],
        help="Optional per-method tag override: method=tag (e.g., adr_paper=check).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Forwarded to run_benchmark.py to reuse an existing output folder.",
    )
    ap.add_argument(
        "--skip_existing",
        action="store_true",
        help="If a method output folder already exists, skip running that method.",
    )
    ap.add_argument(
        "--no_plots",
        action="store_true",
        help="Skip per-method make_plots.py step.",
    )

    args = ap.parse_args()

    # Task-specific PPO defaults (keep Hopper unchanged).
    HOPPER_PPO_DEFAULTS = {"lr": 3e-4, "gamma": 0.99, "n_steps": 2048, "batch_size": 128, "clip_range": 0.2}
    HUMANOID_PPO_DEFAULTS = {"lr": 3e-4, "gamma": 0.99, "n_steps": 8192, "batch_size": 512, "clip_range": 0.2}
    if str(args.algo).lower() == "ppo":
        preset = HUMANOID_PPO_DEFAULTS if str(args.task).lower() == "humanoid" else HOPPER_PPO_DEFAULTS
        for k, v in preset.items():
            if getattr(args, k) is None:
                setattr(args, k, v)
    else:
        # Keep consistent defaults for non-PPO algos when not specified.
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
        args.run_id = _default_run_id(prefix=f"pipeline_{args.task}")

    if args.train_env is None or args.eval_envs is None:
        default_train_env, default_eval_envs = _default_envs_for_task(args.task)
        if args.train_env is None:
            args.train_env = default_train_env
        if args.eval_envs is None:
            args.eval_envs = default_eval_envs

    method_tags = _parse_kv_list(args.method_tag)
    method_dr_configs = _parse_kv_list(args.method_dr_config, task=args.task)
    bench_root = os.path.abspath(args.bench_root)
    _ensure_dir(bench_root)

    # Where the merged report will go
    default_run_name = _run_name(args.algo, args.timesteps, args.seeds, args.tag, args.run_id)
    pipeline_outdir = os.path.join(bench_root, f"pipeline_{default_run_name}")

    # Track per-method run names to pass overrides into pipeline_report
    method_run_overrides: Dict[str, str] = {}

    for method in METHODS_ORDER:
        tag = method_tags.get(method, args.tag)
        run_name = _run_name(args.algo, args.timesteps, args.seeds, tag, args.run_id)
        out_dir = os.path.join(bench_root, method, run_name)
        method_run_overrides[method] = run_name

        dr_cfg = method_dr_configs.get(method, args.dr_config)
        if dr_cfg is not None:
            dr_cfg = _resolve_dr_config_path(dr_cfg, args.task)
            dr_cfg = os.path.abspath(dr_cfg)
            if not os.path.exists(dr_cfg):
                raise FileNotFoundError(f"DR config not found for {method}: {dr_cfg}")

        if args.skip_existing and os.path.isdir(out_dir) and os.path.exists(os.path.join(out_dir, "results.csv")):
            print(f"[SKIP] {method}: already exists: {out_dir}")
            continue

        cmd = [
            sys.executable,
            "-m",
            "sim2real_dr.scripts.run_benchmark",
            "--run_id",
            args.run_id,
            "--method",
            method,
            "--algo",
            args.algo,
            "--timesteps",
            str(args.timesteps),
            "--seeds",
            str(args.seeds),
            "--eval_episodes",
            str(args.eval_episodes),
            "--train_env",
            args.train_env,
            "--eval_envs",
            args.eval_envs,
            "--bench_root",
            bench_root,
            "--range_log_freq",
            str(args.range_log_freq),
            "--lr",
            str(args.lr),
            "--gamma",
            str(args.gamma),
            "--n_steps",
            str(args.n_steps),
            "--batch_size",
            str(args.batch_size),
            "--clip_range",
            str(args.clip_range),
        ]

        # DR config forwarding (skip no_dr)
        if method != "no_dr" and dr_cfg is not None:
            cmd += ["--dr_config", dr_cfg]

        if tag:
            cmd += ["--tag", tag]
        if args.overwrite:
            cmd += ["--overwrite"]

        _run(cmd)

        if not args.no_plots:
            results_csv = os.path.join(out_dir, "results.csv")
            report_out = os.path.join(out_dir, "report")
            _run(
                [
                    sys.executable,
                    "-m",
                    "sim2real_dr.scripts.plotting.make_plots",
                    "--results",
                    results_csv,
                    "--outdir",
                    report_out,
                ]
            )

    # Build pipeline_report command
    report_cmd = [
        sys.executable,
        "-m",
        "sim2real_dr.scripts.plotting.pipeline_report",
        "--bench_root",
        bench_root,
        "--run_name",
        default_run_name,
        "--outdir",
        pipeline_outdir,
    ]

    # Add overrides for methods that don't match the default run name
    for method, run_name in method_run_overrides.items():
        if run_name != default_run_name:
            report_cmd += ["--method_run", f"{method}={run_name}"]

    _run(report_cmd)

    print("\n[DONE] Pipeline completed.")
    print("Report folder:", pipeline_outdir)


if __name__ == "__main__":
    main()
