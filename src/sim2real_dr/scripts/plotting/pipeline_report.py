"""
Create a comparison across DR methods (DORAEMON-like evaluation):
- primary metric: success rate vs gap (success = return >= J_LB)
- primary return statistic: median return vs gap (robust to catastrophic episodes)

By default this script generates a minimal report suitable for a write-up.
Extra diagnostic plots/metrics can be enabled with `--full`.

Usage:
success-rate + median-return curves
python -m sim2real_dr.scripts.plotting.pipeline_report \
    --bench_root ./runs/bench \
    --run_name ppo_500000_seeds5 \
    --outdir ./runs/tmp/reports/pipeline_ppo_500000_seeds5

# Full diagnostics: bars, normalized curves, seed-instability, range widths
python -m sim2real_dr.scripts.plotting.pipeline_report \
    --bench_root ./runs/bench \
    --run_name ppo_500000_seeds5 \
    --outdir ./runs/tmp/reports/pipeline_ppo_500000_seeds5_full \
    --full
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHODS_ORDER = ["no_dr", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"]


@dataclass(frozen=True)
class OutputPaths:
    """Canonical output layout for this report.

    Keep the report root clean and predictable:
    - root/: README + meta checks + main summary
    - root/plots/: all images
    - root/tables/: extra CSVs (debug/diagnostics)
    """

    root: str
    plots: str
    tables: str

    @staticmethod
    def for_outdir(outdir: str) -> "OutputPaths":
        root = os.path.abspath(outdir)
        return OutputPaths(
            root=root,
            plots=os.path.join(root, "plots"),
            tables=os.path.join(root, "tables"),
        )

    def plot_path(self, filename: str) -> str:
        return os.path.join(self.plots, filename)

    def table_path(self, filename: str) -> str:
        return os.path.join(self.tables, filename)

_METHOD_COLORS = {
    "no_dr": "#4C4C4C",
    "udr": "#1f77b4",
    "cdr": "#ff7f0e",
    "adr_simple": "#2ca02c",
    "adr_paper": "#d62728",
    "doraemon": "#9467bd",
}


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "lines.linewidth": 2.4,
        }
    )


def _method_kwargs(method: str) -> Dict:
    return {
        "color": _METHOD_COLORS.get(method, None),
    }


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def ensure_output_dirs(paths: OutputPaths) -> None:
    ensure_dir(paths.root)
    ensure_dir(paths.plots)
    ensure_dir(paths.tables)


def write_json(path: str, payload: Dict) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def resolve_existing_path(raw: str, *, results_csv: str) -> str:
    raw = str(raw).strip()
    if not raw:
        return ""

    results_dir = os.path.dirname(os.path.abspath(results_csv))

    candidates: List[str] = []
    if os.path.isabs(raw):
        candidates.append(raw)
    else:
        candidates.append(os.path.abspath(raw))
        candidates.append(os.path.abspath(os.path.join(results_dir, raw)))
        if raw.startswith("./"):
            candidates.append(os.path.abspath(raw[2:]))

    for c in candidates:
        if c and os.path.exists(c):
            return c
    return ""


def uniform_entropy_proxy_from_ranges(ranges: Dict) -> float:
    """Comparable entropy proxy for uniform DR distributions.

    For a uniform on [lo,hi], differential entropy is log(hi-lo) (+ constant).
    We sum log(width) across all randomized parameters.

    Note: absolute values are not directly comparable to DORAEMON entropy, but
    trends are meaningful (especially within a method).
    """

    if not isinstance(ranges, dict):
        return float("nan")

    logs: List[float] = []
    for group_dict in ranges.values():
        if not isinstance(group_dict, dict):
            continue
        for _, lo_hi in group_dict.items():
            try:
                lo, hi = float(lo_hi[0]), float(lo_hi[1])
                width = hi - lo
                if width <= 0:
                    continue
                logs.append(math.log(width))
            except Exception:
                continue

    if not logs:
        return float("nan")
    return float(np.sum(logs))


def compute_range_entropy_timeseries(results_csv: str) -> pd.DataFrame:
    """Compute per-seed entropy proxy vs timesteps from range_evolution.csv."""

    if not os.path.exists(results_csv):
        return pd.DataFrame()

    try:
        res = pd.read_csv(results_csv)
    except Exception:
        return pd.DataFrame()

    if res.empty or "seed" not in res.columns or "range_log_csv" not in res.columns:
        return pd.DataFrame()

    rows: List[Dict] = []
    tmp = res[["seed", "range_log_csv"]].drop_duplicates()
    for _, r in tmp.iterrows():
        try:
            seed = int(r["seed"])
        except Exception:
            continue

        csv_path = resolve_existing_path(str(r.get("range_log_csv", "") or ""), results_csv=results_csv)
        if not csv_path:
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if df.empty or "timesteps" not in df.columns or "ranges_json" not in df.columns:
            continue

        for _, rr in df.iterrows():
            try:
                t = float(rr["timesteps"])
                ranges = json.loads(str(rr["ranges_json"]))
                ent = uniform_entropy_proxy_from_ranges(ranges)
            except Exception:
                continue
            rows.append({"seed": seed, "timesteps": t, "entropy": ent})

    return pd.DataFrame(rows)


def compute_doraemon_entropy_timeseries(results_csv: str) -> pd.DataFrame:
    """Compute per-seed entropy vs timesteps from Doraemon log CSV."""

    if not os.path.exists(results_csv):
        return pd.DataFrame()

    try:
        res = pd.read_csv(results_csv)
    except Exception:
        return pd.DataFrame()

    if res.empty or "seed" not in res.columns or "doraemon_log_csv" not in res.columns:
        return pd.DataFrame()

    rows: List[Dict] = []
    tmp = res[["seed", "doraemon_log_csv"]].drop_duplicates()
    for _, r in tmp.iterrows():
        try:
            seed = int(r["seed"])
        except Exception:
            continue

        csv_path = resolve_existing_path(str(r.get("doraemon_log_csv", "") or ""), results_csv=results_csv)
        if not csv_path:
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if df.empty or "timesteps" not in df.columns or "stats_json" not in df.columns:
            continue

        # If multiple rows share the same timesteps (new per-update logging), keep latest update.
        if "update" in df.columns:
            try:
                df = df.sort_values(["timesteps", "update"]).groupby("timesteps", as_index=False).tail(1)
            except Exception:
                df = df.sort_values(["timesteps"]).groupby("timesteps", as_index=False).tail(1)
        else:
            df = df.sort_values(["timesteps"]).groupby("timesteps", as_index=False).tail(1)

        for _, rr in df.iterrows():
            try:
                t = float(rr["timesteps"])
                stats = json.loads(str(rr["stats_json"]))
                ent = float(stats.get("entropy_new", float("nan")))
            except Exception:
                continue
            rows.append({"seed": seed, "timesteps": t, "entropy": ent})

    return pd.DataFrame(rows)


def plot_entropy_vs_timesteps(*, per_method: Dict[str, pd.DataFrame], outdir: str) -> None:
    """Plot mean±std entropy curve for each method."""

    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    any_plotted = False

    # If no_dr is missing, synthesize a flat zero reference at the union of timesteps.
    if "no_dr" not in per_method:
        all_ts = []
        for df in per_method.values():
            if df is None or df.empty:
                continue
            all_ts.extend(pd.to_numeric(df.get("timesteps"), errors="coerce").dropna().tolist())
        uniq_ts = sorted({float(t) for t in all_ts})
        if uniq_ts:
            per_method = dict(per_method)
            per_method["no_dr"] = pd.DataFrame(
                {"seed": [-1] * len(uniq_ts), "timesteps": uniq_ts, "entropy": [0.0] * len(uniq_ts)}
            )

    for m in METHODS_ORDER:
        df = per_method.get(m)
        if df is None or df.empty:
            continue

        df = df.copy()
        df["timesteps"] = pd.to_numeric(df["timesteps"], errors="coerce")
        df["entropy"] = pd.to_numeric(df["entropy"], errors="coerce")
        df = df.dropna(subset=["timesteps", "entropy"])
        if df.empty:
            continue

        agg = (
            df.groupby("timesteps", as_index=False)
            .agg(mean_entropy=("entropy", "mean"), std_entropy=("entropy", "std"))
            .sort_values("timesteps")
        )
        x = agg["timesteps"].to_numpy(dtype=float)
        y = agg["mean_entropy"].to_numpy(dtype=float)
        s = np.nan_to_num(agg["std_entropy"].to_numpy(dtype=float), nan=0.0)
        ax.plot(x, y, label=m, **_method_kwargs(m))
        ax.fill_between(x, y - s, y + s, alpha=0.14, color=_METHOD_COLORS.get(m, None))
        any_plotted = True

    if not any_plotted:
        plt.close()
        return

    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Entropy")
    ax.set_title("Entropy vs timesteps")
    ax.legend(ncols=3, frameon=False)
    fig.savefig(os.path.join(outdir, "entropy_vs_timesteps.png"))
    plt.close(fig)


def plot_metric_vs_total_timesteps(
    *,
    df: pd.DataFrame,
    metric_col: str,
    outdir: str,
    title: str,
    ylabel: str,
    filename: str,
) -> None:
    """Plot mean±std of a per-seed metric versus total training timesteps."""

    if df.empty:
        return
    if not {"method", "seed", "timesteps", metric_col}.issubset(set(df.columns)):
        return

    uniq_ts = sorted(pd.to_numeric(df["timesteps"], errors="coerce").dropna().unique().tolist())
    # A curve "vs timesteps" only makes sense if we have >= 2 training budgets.
    # With a single budget, this would collapse to a single x value and be misleading.
    if len(uniq_ts) <= 1:
        return

    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    any_plotted = False
    for m in METHODS_ORDER:
        sub = df[df["method"] == m].copy()
        if sub.empty:
            continue

        sub["timesteps"] = pd.to_numeric(sub["timesteps"], errors="coerce")
        sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
        sub = sub.dropna(subset=["timesteps", metric_col])
        if sub.empty:
            continue

        agg = (
            sub.groupby("timesteps", as_index=False)
            .agg(mean_val=(metric_col, "mean"), std_val=(metric_col, "std"))
            .sort_values("timesteps")
        )
        x = agg["timesteps"].to_numpy(dtype=float)
        y = agg["mean_val"].to_numpy(dtype=float)
        s = np.nan_to_num(agg["std_val"].to_numpy(dtype=float), nan=0.0)

        ax.plot(x, y, label=m, **_method_kwargs(m))
        ax.fill_between(x, y - s, y + s, alpha=0.14, color=_METHOD_COLORS.get(m, None))
        any_plotted = True

    if not any_plotted:
        plt.close()
        return

    ax.set_xlabel("Total training timesteps")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(ncols=3, frameon=False)
    fig.savefig(os.path.join(outdir, filename))
    plt.close(fig)


def plot_metric_vs_gap(
    *,
    merged: pd.DataFrame,
    methods_in_order: List[str],
    gap_levels: List[int],
    metric_col: str,
    outdir: str,
    filename: str,
    title: str,
    ylabel: str,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    if metric_col not in merged.columns:
        return

    d = merged.copy()
    d["gap_level"] = pd.to_numeric(d["gap_level"], errors="coerce")
    d[metric_col] = pd.to_numeric(d[metric_col], errors="coerce")
    d = d.dropna(subset=["gap_level", metric_col])
    if d.empty:
        return

    agg = (
        d.groupby(["method", "gap_level"], as_index=False)
        .agg(mean_val=(metric_col, "mean"), std_val=(metric_col, "std"))
        .sort_values(["method", "gap_level"])
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    for m in methods_in_order:
        sub = agg[agg["method"] == m].sort_values("gap_level")
        if sub.empty:
            continue
        x = sub["gap_level"].to_numpy(dtype=float)
        y = sub["mean_val"].to_numpy(dtype=float)
        s = np.nan_to_num(sub["std_val"].to_numpy(dtype=float), nan=0.0)
        ax.plot(x, y, label=m, **_method_kwargs(m))
        ax.fill_between(x, y - s, y + s, alpha=0.14, color=_METHOD_COLORS.get(m, None))

    ax.set_xlabel("Gap level (0=source, 5=hardest target)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(gap_levels)
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.legend(ncols=3, frameon=False)
    fig.savefig(os.path.join(outdir, filename))
    plt.close(fig)


def compute_targets_by_seed_and_budget(merged: pd.DataFrame) -> pd.DataFrame:
    """Aggregate targets T1..T5 into per-(method, seed, timesteps) metrics.

    Output columns (when available):
    - target_avg_success
    - target_avg_median_return
    - target_avg_mean_return
    """

    if merged.empty:
        return pd.DataFrame()
    if "timesteps" not in merged.columns or "gap_level" not in merged.columns:
        return pd.DataFrame()

    d = merged.copy()
    d["timesteps"] = pd.to_numeric(d["timesteps"], errors="coerce")
    d["gap_level"] = pd.to_numeric(d["gap_level"], errors="coerce")
    d = d.dropna(subset=["timesteps", "gap_level"])
    if d.empty:
        return pd.DataFrame()

    mask_t = (d["gap_level"] >= 1) & (d["gap_level"] <= 5)
    d = d[mask_t].copy()
    if d.empty:
        return pd.DataFrame()

    if "median_return" in d.columns:
        d["median_return"] = pd.to_numeric(d["median_return"], errors="coerce")
    if "mean_return" in d.columns:
        d["mean_return"] = pd.to_numeric(d["mean_return"], errors="coerce")
    if "success_rate" in d.columns:
        d["success_rate"] = pd.to_numeric(d["success_rate"], errors="coerce")

    agg_spec: Dict[str, Tuple[str, str]] = {}
    if "median_return" in d.columns:
        agg_spec["target_avg_median_return"] = ("median_return", "mean")
    if "mean_return" in d.columns:
        agg_spec["target_avg_mean_return"] = ("mean_return", "mean")
    if "success_rate" in d.columns:
        agg_spec["target_avg_success"] = ("success_rate", "mean")

    if not agg_spec:
        return pd.DataFrame()

    return d.groupby(["method", "seed", "timesteps"], as_index=False).agg(**agg_spec)


def auc_trapz(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x)
    x = np.asarray(x)[order]
    y = np.asarray(y)[order]
    return float(np.trapezoid(y, x))


@dataclass
class RunArtifacts:
    method: str
    run_dir: str
    results_csv: str
    meta_json: Optional[str]


def find_run_artifacts(bench_root: str, method: str, run_name: str) -> Optional[RunArtifacts]:
    run_dir = os.path.join(bench_root, method, run_name)
    results_csv = os.path.join(run_dir, "results.csv")
    meta_json = os.path.join(run_dir, "meta.json")
    if not os.path.exists(results_csv):
        return None
    return RunArtifacts(method=method, run_dir=run_dir, results_csv=results_csv, meta_json=meta_json if os.path.exists(meta_json) else None)


def load_meta(meta_path: Optional[str]) -> Dict:
    if not meta_path:
        return {}
    try:
        with open(meta_path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def check_same_ppo_params(metas: Dict[str, Dict]) -> Tuple[bool, Dict[str, Dict]]:
    """Return (ok, per_method_params)."""
    params = {}
    for m, meta in metas.items():
        params[m] = (meta or {}).get("model_hyperparams", {})

    if any(len(p) == 0 for p in params.values()):
        return False, params

    ref_method = next((m for m in METHODS_ORDER if m in params), None)
    if ref_method is None:
        ref_method = next(iter(params), None)
    if ref_method is None:
        return False, params

    first = params[ref_method]
    ok = all(params[m] == first for m in params)
    return ok, params


def compute_seed_metrics(
    df: pd.DataFrame,
    *,
    return_col: str,
    include_full_metrics: bool,
) -> pd.DataFrame:
    """Return per-(method, seed) metrics computed from gap curves.

    Core metrics (shared across all methods):
    - Source return
    - Target avg return
    - Target worst return
    - Target avg success rate

    Success is always the same binary definition during evaluation:
    succ(tau) = 1{ R(tau) >= J_LB }
    """

    if return_col not in df.columns and return_col == "median_return" and "mean_return" in df.columns:
        return_col = "mean_return"

    req = {"method", "seed", "gap_level", return_col}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in merged results: {sorted(missing)}")

    d = df.copy()
    d["gap_level"] = d["gap_level"].astype(int)
    d[return_col] = d[return_col].astype(float)
    has_success = "success_rate" in d.columns
    if has_success:
        d["success_rate"] = d["success_rate"].astype(float)

    rows = []
    for (method, seed), sub in d.groupby(["method", "seed"], as_index=False):
        sub = sub.sort_values("gap_level")
        gaps = sub["gap_level"].to_numpy(dtype=int)
        rets = sub[return_col].to_numpy(dtype=float)
        succ = sub["success_rate"].to_numpy(dtype=float) if has_success else None

        # Baseline at gap=0
        gap0 = None
        if np.any(gaps == 0):
            gap0 = float(rets[gaps == 0][0])

        # Gap=5 (hardest target)
        gap5 = float("nan")
        if np.any(gaps == 5):
            gap5 = float(rets[gaps == 5][0])

        # Targets 1..5 summaries
        target_mask = (gaps >= 1) & (gaps <= 5)
        avg_t1t5 = float(np.mean(rets[target_mask])) if np.any(target_mask) else float("nan")
        worst_t1t5 = float(np.min(rets[target_mask])) if np.any(target_mask) else float("nan")

        auc = auc_trapz(gaps, rets) if include_full_metrics else float("nan")

        succ_auc = float("nan")
        succ_gap5 = float("nan")
        succ_avg_t1t5 = float("nan")
        if has_success and succ is not None:
            succ_auc = auc_trapz(gaps, succ)
            if np.any(gaps == 5):
                succ_gap5 = float(succ[gaps == 5][0])
            target_mask_s = (gaps >= 1) & (gaps <= 5)
            succ_avg_t1t5 = float(np.mean(succ[target_mask_s])) if np.any(target_mask_s) else float("nan")

        row = {
            "method": method,
            "seed": int(seed),
            "auc": auc,
            "gap0_return": float("nan") if gap0 is None else float(gap0),
            "gap5_return": float(gap5),
            "avg_target1to5": avg_t1t5,
            "worst_target1to5": worst_t1t5,
            "success_auc": succ_auc,
            "success_gap5": succ_gap5,
            "success_avg_target1to5": succ_avg_t1t5,
        }

        if include_full_metrics:
            std_t1t5 = float(np.std(rets[target_mask])) if np.any(target_mask) else float("nan")

            drop_g0_g5 = float("nan")
            if gap0 is not None and np.any(gaps == 5):
                drop_g0_g5 = float(gap0 - float(rets[gaps == 5][0]))

            robust_ratio = float("nan")
            if gap0 is not None and np.isfinite(avg_t1t5) and abs(gap0) > 1e-9:
                robust_ratio = float(avg_t1t5 / gap0)

            row.update(
                {
                    "std_target1to5": std_t1t5,
                    "drop_gap0_to_gap5": drop_g0_g5,
                    "robust_ratio_t1t5_over_g0": robust_ratio,
                }
            )

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_range_widths(results_csv: str) -> pd.DataFrame:
    """Summarize final avg widths per seed from range logs referenced by results.csv.

    Output columns: seed, avg_width_mass, avg_width_friction, avg_width_damping, avg_width_all
    """

    def _avg_width(group_dict: Dict) -> float:
        if not isinstance(group_dict, dict) or len(group_dict) == 0:
            return float("nan")
        widths = []
        for _, lo_hi in group_dict.items():
            try:
                lo, hi = float(lo_hi[0]), float(lo_hi[1])
                widths.append(hi - lo)
            except Exception:
                continue
        return float(np.mean(widths)) if widths else float("nan")

    rows = []
    if not os.path.exists(results_csv):
        return pd.DataFrame(rows)

    try:
        res = pd.read_csv(results_csv)
    except Exception:
        return pd.DataFrame(rows)

    if res.empty or "range_log_csv" not in res.columns or "seed" not in res.columns:
        return pd.DataFrame(rows)

    tmp = res[["seed", "range_log_csv"]].drop_duplicates()
    for _, r in tmp.iterrows():
        try:
            seed = int(r["seed"])
        except Exception:
            continue

        csv_path = resolve_existing_path(str(r.get("range_log_csv", "") or ""), results_csv=results_csv)
        if not csv_path:
            continue

        try:
            df = pd.read_csv(csv_path)
            if df.empty:
                continue
            last = df.iloc[-1]
            ranges = json.loads(str(last["ranges_json"]))
        except Exception:
            continue

        mass = _avg_width(ranges.get("mass", {}))
        friction = _avg_width(ranges.get("friction", {}))
        damping = _avg_width(ranges.get("damping", {}))

        all_widths = [w for w in [mass, friction, damping] if np.isfinite(w)]
        avg_all = float(np.mean(all_widths)) if all_widths else float("nan")

        rows.append(
            {
                "seed": seed,
                "avg_width_mass": mass,
                "avg_width_friction": friction,
                "avg_width_damping": damping,
                "avg_width_all": avg_all,
            }
        )

    return pd.DataFrame(rows)


def plot_pipeline_bars(summary: pd.DataFrame, outdir: str) -> None:
    """Legacy/diagnostic bar plots (full mode only)."""

    # AUC bar
    plt.figure()
    plt.bar(summary["method"], summary["auc_mean"], yerr=summary["auc_std"], capsize=3)
    plt.ylabel("AUC (return vs gap)")
    plt.title("Robustness AUC (higher is better)")
    plt.xticks(rotation=20, ha="right")
    plt.savefig(os.path.join(outdir, "pipeline_auc.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Worst-case bar
    plt.figure()
    plt.bar(summary["method"], summary["worst_mean"], yerr=summary["worst_std"], capsize=3)
    plt.ylabel("Worst return on targets (T1..T5)")
    plt.title("Worst-case robustness (higher is better)")
    plt.xticks(rotation=20, ha="right")
    plt.savefig(os.path.join(outdir, "pipeline_worst_target1to5.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Success rate at gap=5
    if "success_gap5_mean" in summary.columns and summary["success_gap5_mean"].notna().any():
        plt.figure()
        plt.bar(summary["method"], summary["success_gap5_mean"], yerr=summary.get("success_gap5_std", 0.0), capsize=3)
        plt.ylabel("Success rate at gap=5")
        plt.title("Hardest target success rate (higher is better)")
        plt.xticks(rotation=20, ha="right")
        plt.savefig(os.path.join(outdir, "pipeline_success_gap5.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Instability proxy: std of avg_target1to5 across seeds
    plt.figure()
    plt.bar(summary["method"], summary["avg_t1t5_std"], capsize=3)
    plt.ylabel("Std across seeds (avg return on T1..T5)")
    plt.title("Seed instability (lower is better)")
    plt.xticks(rotation=20, ha="right")
    plt.savefig(os.path.join(outdir, "pipeline_seed_instability.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Robustness ratio: target/source
    if "robust_ratio_mean" in summary.columns:
        plt.figure()
        plt.bar(summary["method"], summary["robust_ratio_mean"], yerr=summary.get("robust_ratio_std", None), capsize=3)
        plt.axhline(1.0, linestyle="--", linewidth=1.0)
        plt.ylabel("(mean return T1..T5) / (return gap0)")
        plt.title("Robustness ratio (higher is better; 1.0 = no drop)")
        plt.xticks(rotation=20, ha="right")
        plt.savefig(os.path.join(outdir, "pipeline_robust_ratio.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Source vs hardest target
    if "gap0_mean" in summary.columns and "gap5_mean" in summary.columns:
        x = np.arange(len(summary["method"]))
        width = 0.38
        plt.figure()
        plt.bar(x - width / 2, summary["gap0_mean"], width=width, label="gap0 (source)")
        plt.bar(x + width / 2, summary["gap5_mean"], width=width, label="gap5 (hardest target)")
        plt.xticks(x, summary["method"], rotation=20, ha="right")
        plt.ylabel("Return")
        plt.title("Source vs hardest target")
        plt.legend()
        plt.savefig(os.path.join(outdir, "pipeline_source_vs_gap5.png"), dpi=150, bbox_inches="tight")
        plt.close()


def main() -> None:
    apply_paper_style()
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_root", required=True, help="Path to benchmark root (e.g., ./runs/bench)")
    ap.add_argument("--run_name", required=True, help="Default run folder name (e.g., ppo_500000_seeds5)")
    ap.add_argument(
        "--run_names",
        default=None,
        help=(
            "Optional comma-separated list of run folder names to merge (for curves vs total timesteps). "
            "If provided, all runs are loaded for all methods and timesteps-based plots are generated. "
            "Example: --run_names ppo_1000000_seeds5__v1,ppo_5000000_seeds5__v1"
        ),
    )
    ap.add_argument(
        "--outdir",
        required=True,
        help="Report root folder. Outputs are written to <outdir>/plots and <outdir>/tables.",
    )
    ap.add_argument(
        "--include_methods",
        default=",".join(METHODS_ORDER),
        help="Comma-separated methods to include (default: standard pipeline order)",
    )
    ap.add_argument(
        "--method_run",
        action="append",
        default=[],
        help=(
            "Optional per-method run override of the form method=run_folder_name. "
            "Example: --method_run adr_paper=ppo_500000_seeds5_check"
        ),
    )
    ap.add_argument(
        "--return_metric",
        choices=["median", "mean"],
        default="median",
        help=(
            "Which return statistic to use for return-based summaries/plots. "
            "Default is 'median' (paper-style). Falls back to mean if median_return is missing."
        ),
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help=(
            "Generate legacy + diagnostic plots/metrics (AUC bars, worst-case bars, normalized plots, "
            "seed-instability, robustness ratio, range-width summaries, etc.). "
            "Default output is paper-style and minimal."
        ),
    )
    args = ap.parse_args()

    run_names: List[str]
    if args.run_names:
        run_names = [x.strip() for x in str(args.run_names).split(",") if x.strip()]
        if args.method_run:
            raise ValueError("--method_run is not supported together with --run_names")
    else:
        run_names = [args.run_name]

    methods = [m.strip() for m in args.include_methods.split(",") if m.strip()]

    overrides: Dict[str, str] = {}
    for item in args.method_run:
        if "=" not in item:
            raise ValueError(f"Invalid --method_run value: {item}. Expected method=run_name")
        m, rn = item.split("=", 1)
        overrides[m.strip()] = rn.strip()

    artifacts: List[RunArtifacts] = []
    for m in methods:
        for rn in run_names:
            run_name = overrides.get(m, rn) if (not args.run_names) else rn
            a = find_run_artifacts(args.bench_root, m, run_name)
            if a is None:
                # In multi-run mode, allow partial availability.
                if args.run_names:
                    print(f"[WARN] Missing results.csv for method={m} run_name={run_name} under {args.bench_root}")
                    continue
                raise FileNotFoundError(
                    f"Missing results.csv for method={m} run_name={run_name} under {args.bench_root}"
                )
            artifacts.append(a)

    if not artifacts:
        raise FileNotFoundError("No results.csv found for the requested methods/run(s)")

    out = OutputPaths.for_outdir(args.outdir)
    ensure_output_dirs(out)

    # Merge results
    frames = []
    metas = {}
    for a in artifacts:
        df = pd.read_csv(a.results_csv)
        # Keep provenance for debugging multi-run reports.
        df["_run_dir"] = a.run_dir
        frames.append(df)
        metas[a.method] = load_meta(a.meta_json)

    merged = pd.concat(frames, ignore_index=True)
    if args.full:
        merged.to_csv(out.table_path("merged_results.csv"), index=False)

    # Verify common settings
    ok_ppo, ppo_params = check_same_ppo_params(metas)

    # Check that success threshold is consistent across methods (paper requires a shared J_LB)
    thresholds_by_method: Dict[str, List[float]] = {}
    same_success_threshold = True
    global_success_threshold = float("nan")
    if "success_return_threshold" in merged.columns:
        for m, sub in merged.groupby("method"):
            vals = [float(v) for v in sub["success_return_threshold"].dropna().unique().tolist()]
            thresholds_by_method[m] = sorted(vals)
            if len(vals) > 1:
                same_success_threshold = False
        # across methods
        uniq_all = sorted({v for vs in thresholds_by_method.values() for v in vs})
        if len(uniq_all) > 1:
            same_success_threshold = False
        if len(uniq_all) == 1:
            global_success_threshold = float(uniq_all[0])

    if not args.full and "success_rate" in merged.columns and not same_success_threshold:
        raise ValueError(
            "Paper-mode requires a single shared success_return_threshold (J_LB) across all methods. "
            "Found mismatched thresholds; see meta_check.json for details."
        )

    write_json(
        os.path.join(out.root, "meta_check.json"),
        {
            "same_ppo_hyperparams": ok_ppo,
            "ppo_hyperparams_by_method": ppo_params,
            "same_success_threshold": same_success_threshold,
            "success_return_threshold_by_method": thresholds_by_method,
            "success_return_threshold_global": global_success_threshold,
        },
    )

    # Choose return column (default: median return)
    return_col = "median_return" if args.return_metric == "median" else "mean_return"
    if return_col not in merged.columns and return_col == "median_return":
        return_col = "mean_return"

    # Metrics
    seed_metrics = compute_seed_metrics(merged, return_col=return_col, include_full_metrics=args.full)

    # Main table:
    # - Source return
    # - Target avg return
    # - Target worst return
    # - Target avg success rate
    agg_spec = {
        "source_return_mean": ("gap0_return", "mean"),
        "source_return_std": ("gap0_return", "std"),
        "target_avg_return_mean": ("avg_target1to5", "mean"),
        "target_avg_return_std": ("avg_target1to5", "std"),
        "target_worst_return_mean": ("worst_target1to5", "mean"),
        "target_worst_return_std": ("worst_target1to5", "std"),
        "target_avg_success_mean": ("success_avg_target1to5", "mean"),
        "target_avg_success_std": ("success_avg_target1to5", "std"),
    }
    if args.full:
        agg_spec.update(
            {
                "auc_mean": ("auc", "mean"),
                "auc_std": ("auc", "std"),
                "gap5_mean": ("gap5_return", "mean"),
                "gap5_std": ("gap5_return", "std"),
                "success_auc_mean": ("success_auc", "mean"),
                "success_auc_std": ("success_auc", "std"),
                "success_gap5_mean": ("success_gap5", "mean"),
                "success_gap5_std": ("success_gap5", "std"),
                "std_t1t5_mean": ("std_target1to5", "mean"),
                "std_t1t5_std": ("std_target1to5", "std"),
                "drop_mean": ("drop_gap0_to_gap5", "mean"),
                "drop_std": ("drop_gap0_to_gap5", "std"),
                "robust_ratio_mean": ("robust_ratio_t1t5_over_g0", "mean"),
                "robust_ratio_std": ("robust_ratio_t1t5_over_g0", "std"),
            }
        )

    summary = seed_metrics.groupby("method", as_index=False).agg(**agg_spec)

    # Add J_LB to the table for report clarity.
    if "success_rate" in merged.columns and np.isfinite(global_success_threshold):
        summary["success_return_threshold"] = global_success_threshold

    if args.full:
        # A didactic “stability-adjusted” score (optional, for sorting/reading): higher is better.
        # This is NOT used to change training, only to quantify the trade-off.
        summary["auc_minus_std"] = summary["auc_mean"] - summary["auc_std"].fillna(0.0)

    # Keep requested order where possible
    order = {m: i for i, m in enumerate(METHODS_ORDER)}
    summary["_order"] = summary["method"].map(lambda m: order.get(m, 999))
    summary = summary.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    # Keep the main table in report root for quick access.
    summary.to_csv(os.path.join(out.root, "pipeline_summary.csv"), index=False)
    if args.full:
        seed_metrics.to_csv(out.table_path("pipeline_seed_metrics.csv"), index=False)

    # Entropy vs timesteps.
    # - DORAEMON: entropy_new from Doraemon log
    # - UDR/CDR/ADR*: log-width proxy computed from range logs
    entropy_by_method: Dict[str, pd.DataFrame] = {}
    for a in artifacts:
        if a.method == "doraemon":
            ent = compute_doraemon_entropy_timeseries(a.results_csv)
        else:
            ent = compute_range_entropy_timeseries(a.results_csv)

        if ent is None or ent.empty:
            continue

        ent = ent.copy()
        ent["method"] = a.method
        if a.method in entropy_by_method:
            entropy_by_method[a.method] = pd.concat([entropy_by_method[a.method], ent], ignore_index=True)
        else:
            entropy_by_method[a.method] = ent

    if entropy_by_method:
        all_ent = pd.concat(list(entropy_by_method.values()), ignore_index=True)
        all_ent.to_csv(out.table_path("pipeline_entropy_by_seed.csv"), index=False)
        plot_entropy_vs_timesteps(per_method=entropy_by_method, outdir=out.plots)

    # Default outputs (clean set of merged plots)
    gaps = sorted(pd.to_numeric(merged["gap_level"], errors="coerce").dropna().astype(int).unique().tolist())
    methods_in_order = summary["method"].tolist()

    # Return vs gap: generate both median and mean curves
    if "median_return" in merged.columns:
        plot_metric_vs_gap(
            merged=merged,
            methods_in_order=methods_in_order,
            gap_levels=gaps,
            metric_col="median_return",
            outdir=out.plots,
            filename="median_return_vs_gap.png",
            title="Median return vs gap",
            ylabel="Median return",
        )
    if "mean_return" in merged.columns:
        plot_metric_vs_gap(
            merged=merged,
            methods_in_order=methods_in_order,
            gap_levels=gaps,
            metric_col="mean_return",
            outdir=out.plots,
            filename="mean_return_vs_gap.png",
            title="Mean return vs gap",
            ylabel="Mean return",
        )

    # Global success vs gap
    if "success_rate" in merged.columns:
        title = "Global success rate vs gap"
        if np.isfinite(global_success_threshold):
            title += f" (J_LB={global_success_threshold:g})"
        plot_metric_vs_gap(
            merged=merged,
            methods_in_order=methods_in_order,
            gap_levels=gaps,
            metric_col="success_rate",
            outdir=out.plots,
            filename="global_success_vs_gap.png",
            title=title,
            ylabel="Success rate",
            ylim=(-0.02, 1.02),
        )

    if args.full:
        # Normalized curve (diagnostic): divide each method curve by its gap0 value.
        if return_col in merged.columns:
            agg = (
                merged.groupby(["method", "gap_level"], as_index=False)
                .agg(mean_return=(return_col, "mean"))
            )
            fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
            for m in summary["method"].tolist():
                sub = agg[agg["method"] == m].sort_values("gap_level")
                if not np.any(sub["gap_level"].to_numpy() == 0):
                    continue
                base = float(sub[sub["gap_level"] == 0]["mean_return"].to_numpy()[0])
                x = sub["gap_level"].to_numpy()
                y = sub["mean_return"].to_numpy() / max(1e-9, base)
                ax.plot(x, y, label=m, **_method_kwargs(m))
            ax.set_xlabel("Gap level (0..5)")
            ax.set_ylabel("Normalized return (gap0=1.0)")
            ax.set_title("Robustness profile (normalized)")
            ax.set_xticks(gaps)
            ax.legend(ncols=3, frameon=False)
            fig.savefig(out.plot_path("pipeline_perf_vs_gap_normalized.png"))
            plt.close(fig)

        # Bars (legacy/diagnostic)
        plot_pipeline_bars(summary, out.plots)

    if args.full:
        # Summarize final range widths for DR methods
        range_rows = []
        for a in artifacts:
            ranges_df = summarize_range_widths(a.results_csv)
            if ranges_df.empty:
                continue
            ranges_df["method"] = a.method
            range_rows.append(ranges_df)

        if range_rows:
            ranges_all = pd.concat(range_rows, ignore_index=True)
            ranges_all.to_csv(out.table_path("pipeline_range_widths_by_seed.csv"), index=False)

            ranges_summary = (
                ranges_all.groupby("method", as_index=False)
                .agg(
                    avg_width_all_mean=("avg_width_all", "mean"),
                    avg_width_all_std=("avg_width_all", "std"),
                    avg_width_mass_mean=("avg_width_mass", "mean"),
                    avg_width_friction_mean=("avg_width_friction", "mean"),
                    avg_width_damping_mean=("avg_width_damping", "mean"),
                )
            )
            ranges_summary["_order"] = ranges_summary["method"].map(lambda m: order.get(m, 999))
            ranges_summary = ranges_summary.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
            ranges_summary.to_csv(out.table_path("pipeline_range_widths_summary.csv"), index=False)

            plt.figure()
            plt.bar(
                ranges_summary["method"],
                ranges_summary["avg_width_all_mean"],
                yerr=np.nan_to_num(ranges_summary["avg_width_all_std"], nan=0.0),
                capsize=3,
            )
            plt.ylabel("Final avg DR width (mass/friction/damping avg)")
            plt.title("Final DR range width (higher = broader randomization)")
            plt.xticks(rotation=20, ha="right")
            plt.savefig(out.plot_path("pipeline_range_widths.png"), dpi=150, bbox_inches="tight")
            plt.close()

    # Plots vs total training timesteps.
    # These are only generated when multiple distinct training budgets are present
    # (e.g., by merging multiple runs with different --timesteps via --run_names).
    per_seed_budget = compute_targets_by_seed_and_budget(merged)
    if not per_seed_budget.empty:
        per_seed_budget.to_csv(out.table_path("pipeline_targets_by_seed_and_budget.csv"), index=False)

        uniq_ts = sorted(pd.to_numeric(per_seed_budget["timesteps"], errors="coerce").dropna().unique().tolist())
        if len(uniq_ts) >= 2:
            if "target_avg_median_return" in per_seed_budget.columns:
                plot_metric_vs_total_timesteps(
                    df=per_seed_budget.rename(columns={"target_avg_median_return": "val"}),
                    metric_col="val",
                    outdir=out.plots,
                    title="Target median return vs total timesteps (avg over T1..T5)",
                    ylabel="Target avg median return",
                    filename="median_return_vs_timesteps.png",
                )

            if "target_avg_mean_return" in per_seed_budget.columns:
                plot_metric_vs_total_timesteps(
                    df=per_seed_budget.rename(columns={"target_avg_mean_return": "val"}),
                    metric_col="val",
                    outdir=out.plots,
                    title="Target mean return vs total timesteps (avg over T1..T5)",
                    ylabel="Target avg mean return",
                    filename="mean_return_vs_timesteps.png",
                )

            if "target_avg_success" in per_seed_budget.columns:
                plot_metric_vs_total_timesteps(
                    df=per_seed_budget,
                    metric_col="target_avg_success",
                    outdir=out.plots,
                    title="Global target success rate vs total timesteps (avg over T1..T5)",
                    ylabel="Success rate",
                    filename="global_success_vs_timesteps.png",
                )

    # Write a small human-readable note
    note_lines = []
    note_lines.append(f"default_run_name: {args.run_name}")
    if overrides:
        note_lines.append(f"run_overrides: {overrides}")
    note_lines.append(f"methods: {', '.join(methods)}")
    if ok_ppo:
        note_lines.append("PPO hyperparameters: OK (identical across methods per meta.json)")
    else:
        note_lines.append("PPO hyperparameters: NOT VERIFIED (some meta.json missing model_hyperparams or mismatch)")
    note_lines.append(f"return_metric: {args.return_metric} (column used: {return_col})")
    note_lines.append(f"mode: {'full' if args.full else 'paper'}")
    if "success_return_threshold" in merged.columns:
        note_lines.append(f"same_success_threshold: {same_success_threshold}")
        if np.isfinite(global_success_threshold):
            note_lines.append(f"J_LB (success_return_threshold): {global_success_threshold:g}")
    note_lines.append("\nKey outputs:")
    note_lines.append("- pipeline_summary.csv (main table)")
    note_lines.append("- meta_check.json")
    note_lines.append("- plots/ (all figures)")
    note_lines.append("- tables/ (extra CSVs; debug/diagnostics)")

    for fn in [
        "entropy_vs_timesteps.png",
        "global_success_vs_timesteps.png",
        "median_return_vs_timesteps.png",
        "mean_return_vs_timesteps.png",
        "global_success_vs_gap.png",
        "median_return_vs_gap.png",
        "mean_return_vs_gap.png",
    ]:
        if os.path.exists(out.plot_path(fn)):
            note_lines.append(f"- plots/{fn}")
    if args.full:
        note_lines.append("\nExtra outputs (full mode):")
        note_lines.append("- tables/merged_results.csv")
        note_lines.append("- tables/pipeline_seed_metrics.csv")
        note_lines.append("- plots/pipeline_perf_vs_gap_normalized.png")
        note_lines.append("- plots/pipeline_auc.png / plots/pipeline_worst_target1to5.png / plots/pipeline_seed_instability.png")
        note_lines.append("- plots/pipeline_robust_ratio.png / plots/pipeline_source_vs_gap5.png")
        note_lines.append("- (optional) tables/pipeline_range_widths*.csv and plots/pipeline_range_widths.png")

    with open(os.path.join(out.root, "README_pipeline.txt"), "w") as f:
        f.write("\n".join(note_lines) + "\n")

    print(f"[OK] Pipeline report saved to: {out.root}")


if __name__ == "__main__":
    main()
