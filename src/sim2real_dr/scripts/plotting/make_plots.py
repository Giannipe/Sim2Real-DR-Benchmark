"""
Single entrypoint to generate plots/tables from a benchmark `results.csv`.

Default outputs, written under the report root:
- summary_table.csv (return + success by gap, mean±std across seeds)
- plots/return_vs_gap.png (median return vs gap by default, mean±std shading)
- plots/success_vs_gap.png (success rate vs gap, if available)

Extra outputs (only with --full):
- plots/perf_vs_gap_normalized.png (normalized by gap0)
- plots/drop_vs_gap.png
- plots/robustness_auc.png + tables/auc_table.csv (AUC of return vs gap)
- plots/barplot_worst_case.png (gap=5)
- tables/avg_target1to5.csv
- plots/range_evolution/* + tables/range_evolution/* (if range_log_csv exists)
- plots/doraemon_evolution/* + tables/doraemon_evolution/* (if doraemon_log_csv exists)
"""

from __future__ import annotations

import os
import datetime
import secrets
import json
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# Keep style consistent across the project (same palette as pipeline_report).
METHODS_ORDER = ["no_dr", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"]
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
    return {"color": _METHOD_COLORS.get(method, None)}


@dataclass(frozen=True)
class OutputPaths:
    """Canonical output layout for per-method reports.

    - root/: README + main summary table
    - root/plots/: all images
    - root/tables/: extra CSVs
    """

    root: str
    plots: str
    tables: str

    @staticmethod
    def for_outdir(outdir: str) -> "OutputPaths":
        root = os.path.abspath(outdir)
        return OutputPaths(root=root, plots=os.path.join(root, "plots"), tables=os.path.join(root, "tables"))

    def plot_path(self, filename: str) -> str:
        return os.path.join(self.plots, filename)

    def table_path(self, filename: str) -> str:
        return os.path.join(self.tables, filename)


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def ensure_output_dirs(out: OutputPaths) -> None:
    ensure_dir(out.root)
    ensure_dir(out.plots)
    ensure_dir(out.tables)


def ensure_named_subdirs(out: OutputPaths, name: str) -> tuple[str, str]:
    """Return (plot_subdir, table_subdir) under plots/ and tables/."""

    plot_subdir = os.path.join(out.plots, name)
    table_subdir = os.path.join(out.tables, name)
    ensure_dir(plot_subdir)
    ensure_dir(table_subdir)
    return plot_subdir, table_subdir


def normalize_update_type(t: str) -> str:
    if t is None:
        return "unknown"
    t = str(t).strip().lower()

    # canonicalize common spellings
    t = t.replace("-", "_").replace(" ", "_")

    if t in ("noupdate", "no_update", "none"):
        return "no_update"

    # main entropy maximization
    if t == "entropy_max":
        return "entropy_max"

    # entropy maximization that started from backup solution
    if "entropy_max" in t and "backup" in t:
        return "entropy_max_from_backup"

    # backup / feasibility recovery steps
    if "backup" in t or "recovery" in t or "feasibility" in t:
        # distinguish if it's strictly backup without entropy step
        if "only" in t:
            return "backup_only"
        return "backup"

    return "unknown"


def auc_trapz(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x)
    x = np.asarray(x)[order]
    y = np.asarray(y)[order]
    return float(np.trapezoid(y, x))


def _agg_across_seeds(df: pd.DataFrame) -> pd.DataFrame:
    # mean of mean_return across seeds, and std across seeds
    agg = (
        df.groupby(["method", "gap_level"], as_index=False)
        .agg(mean=("mean_return", "mean"), std=("mean_return", "std"))
    )
    return agg


def _agg_across_seeds_col(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    agg = (
        df.groupby(["method", "gap_level"], as_index=False)
        .agg(mean=(value_col, "mean"), std=(value_col, "std"))
    )
    return agg


def _extract_range_logs(df: pd.DataFrame) -> Dict[int, str]:
    if "range_log_csv" not in df.columns:
        return {}
    if "seed" not in df.columns:
        return {}

    out: Dict[int, str] = {}
    tmp = df[["seed", "range_log_csv"]].drop_duplicates()
    for _, r in tmp.iterrows():
        try:
            seed = int(r["seed"])
        except Exception:
            continue
        path = str(r.get("range_log_csv", "") or "").strip()
        if not path:
            continue
        out[seed] = path
    return out


def _compute_range_widths(range_csv_path: str) -> pd.DataFrame:
    """Return timesteps + average widths per group for one seed."""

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

    df = pd.read_csv(range_csv_path)
    if df.empty or "timesteps" not in df.columns or "ranges_json" not in df.columns:
        return pd.DataFrame()

    rows = []
    for _, row in df.iterrows():
        try:
            ranges = json.loads(str(row["ranges_json"]))
        except Exception:
            continue

        mass = _avg_width(ranges.get("mass", {}))
        friction = _avg_width(ranges.get("friction", {}))
        damping = _avg_width(ranges.get("damping", {}))
        all_widths = [w for w in [mass, friction, damping] if np.isfinite(w)]
        avg_all = float(np.mean(all_widths)) if all_widths else float("nan")

        rows.append(
            {
                "timesteps": float(row["timesteps"]),
                "avg_width_mass": mass,
                "avg_width_friction": friction,
                "avg_width_damping": damping,
                "avg_width_all": avg_all,
            }
        )

    return pd.DataFrame(rows)


def _plot_range_evolution(df_results: pd.DataFrame, out: OutputPaths, results_csv_path: str) -> None:
    seed_to_path = _extract_range_logs(df_results)
    if not seed_to_path:
        return

    # Only keep logs that exist
    items: List[Tuple[int, str]] = []
    results_dir = os.path.dirname(os.path.abspath(results_csv_path))

    def _resolve_existing_path(raw: str) -> str:
        raw = str(raw).strip()
        if not raw:
            return ""

        candidates: List[str] = []
        if os.path.isabs(raw):
            candidates.append(raw)
        else:
            # 1) relative to current working directory (matches how run_benchmark writes paths like ./runs/bench/...)
            candidates.append(os.path.abspath(raw))
            # 2) relative to the folder containing results.csv
            candidates.append(os.path.abspath(os.path.join(results_dir, raw)))
            # 3) if raw already contains a legacy prefix, try stripping leading './'
            if raw.startswith("./"):
                candidates.append(os.path.abspath(raw[2:]))

        for c in candidates:
            if c and os.path.exists(c):
                return c
        return ""

    for seed, path in seed_to_path.items():
        p = _resolve_existing_path(path)
        if p:
            items.append((seed, p))

    if not items:
        return

    widths_by_seed = []
    for seed, csv_path in items:
        w = _compute_range_widths(csv_path)
        if w.empty:
            continue
        w["seed"] = int(seed)
        widths_by_seed.append(w)

    if not widths_by_seed:
        return

    plot_dir, table_dir = ensure_named_subdirs(out, "range_evolution")

    all_w = pd.concat(widths_by_seed, ignore_index=True)
    all_w.to_csv(os.path.join(table_dir, "range_widths_by_seed.csv"), index=False)

    # Mean over seeds
    mean_w = (
        all_w.groupby("timesteps", as_index=False)
        .agg(
            avg_width_mass=("avg_width_mass", "mean"),
            avg_width_friction=("avg_width_friction", "mean"),
            avg_width_damping=("avg_width_damping", "mean"),
            avg_width_all=("avg_width_all", "mean"),
        )
        .sort_values("timesteps")
    )

    plt.figure()
    plt.plot(mean_w["timesteps"], mean_w["avg_width_mass"], label="mass")
    plt.plot(mean_w["timesteps"], mean_w["avg_width_friction"], label="friction")
    plt.plot(mean_w["timesteps"], mean_w["avg_width_damping"], label="damping")
    plt.plot(mean_w["timesteps"], mean_w["avg_width_all"], label="all")
    plt.xlabel("Timesteps")
    plt.ylabel("Average DR range width (hi-lo)")
    plt.title("DR range width evolution (mean across seeds)")
    plt.legend()
    plt.savefig(os.path.join(plot_dir, "range_width_by_group_mean.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Final widths (per seed)
    last = (
        all_w.sort_values(["seed", "timesteps"]).groupby("seed", as_index=False).tail(1)
    )
    plt.figure()
    plt.bar(last["seed"].astype(str), last["avg_width_all"].astype(float))
    plt.xlabel("Seed")
    plt.ylabel("Final avg width (mass/friction/damping avg)")
    plt.title("Final DR range width (per seed)")
    plt.xticks(rotation=30, ha="right")
    plt.savefig(os.path.join(plot_dir, "final_range_widths.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_adr_expand_shrink(df_results: pd.DataFrame, out: OutputPaths, results_csv_path: str) -> None:
    """For ADR, infer expansion/shrink events from DR width changes in range_evolution.csv."""

    seed_to_path = _extract_range_logs(df_results)
    if not seed_to_path:
        return

    results_dir = os.path.dirname(os.path.abspath(results_csv_path))

    def _resolve_existing_path(raw: str) -> str:
        raw = str(raw).strip()
        if not raw:
            return ""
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

    widths_by_seed = []
    for seed, path in seed_to_path.items():
        p = _resolve_existing_path(path)
        if not p:
            continue
        w = _compute_range_widths(p)
        if w.empty or "avg_width_all" not in w.columns:
            continue
        w = w.sort_values("timesteps")
        w["seed"] = int(seed)
        widths_by_seed.append(w)

    if not widths_by_seed:
        return

    plot_dir, table_dir = ensure_named_subdirs(out, "adr_diagnostics")

    all_w = pd.concat(widths_by_seed, ignore_index=True)
    all_w.to_csv(os.path.join(table_dir, "adr_range_widths_by_seed.csv"), index=False)

    # Infer event counts from width deltas
    eps = 1e-9
    event_rows = []
    summary_rows = []
    for seed, g in all_w.groupby("seed"):
        g = g.sort_values("timesteps").copy()
        d = g["avg_width_all"].astype(float).diff()
        expand = (d > eps).astype(int)
        shrink = (d < -eps).astype(int)
        g["expand_event"] = expand
        g["shrink_event"] = shrink
        g["expand_cum"] = expand.cumsum()
        g["shrink_cum"] = shrink.cumsum()
        for _, r in g.iterrows():
            event_rows.append(
                {
                    "seed": int(seed),
                    "timesteps": float(r["timesteps"]),
                    "expand_cum": int(r["expand_cum"]),
                    "shrink_cum": int(r["shrink_cum"]),
                }
            )
        summary_rows.append(
            {
                "seed": int(seed),
                "num_expands": int(expand.sum()),
                "num_shrinks": int(shrink.sum()),
            }
        )

    events = pd.DataFrame(event_rows)
    summary = pd.DataFrame(summary_rows).sort_values("seed")
    events.to_csv(os.path.join(table_dir, "adr_expand_shrink_cumulative_by_seed.csv"), index=False)
    summary.to_csv(os.path.join(table_dir, "adr_expand_shrink_counts_by_seed.csv"), index=False)

    # Plot: totals per seed
    plt.figure("ADR expand/shrink counts")
    x = np.arange(len(summary))
    plt.bar(x - 0.2, summary["num_expands"].to_numpy(), width=0.4, label="expands")
    plt.bar(x + 0.2, summary["num_shrinks"].to_numpy(), width=0.4, label="shrinks")
    plt.xticks(x, summary["seed"].astype(str).to_numpy(), rotation=30, ha="right")
    plt.xlabel("Seed")
    plt.ylabel("Count")
    plt.title("ADR: number of range expansions/shrinks (inferred)")
    plt.legend()
    plt.savefig(os.path.join(plot_dir, "adr_expand_shrink_counts.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot: mean cumulative over seeds
    mean_e = (
        events.groupby("timesteps", as_index=False)
        .agg(expand_cum=("expand_cum", "mean"), shrink_cum=("shrink_cum", "mean"))
        .sort_values("timesteps")
    )
    plt.figure("ADR expand/shrink cumulative")
    plt.plot(mean_e["timesteps"], mean_e["expand_cum"], label="expands (mean cum)")
    plt.plot(mean_e["timesteps"], mean_e["shrink_cum"], label="shrinks (mean cum)")
    plt.xlabel("Timesteps")
    plt.ylabel("Cumulative count")
    plt.title("ADR: cumulative expansions/shrinks vs training")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plot_dir, "adr_expand_shrink_cumulative.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_training_curve(df_results: pd.DataFrame, out: OutputPaths, results_csv_path: str) -> None:
    """Plot training curve from SB3 Monitor logs (monitor.csv) across seeds."""

    if "log_dir" not in df_results.columns or "seed" not in df_results.columns:
        return

    results_dir = os.path.dirname(os.path.abspath(results_csv_path))

    def _resolve_existing_path(raw: str) -> str:
        raw = str(raw).strip()
        if not raw:
            return ""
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

    # Unique log dir per seed
    tmp = df_results[["seed", "log_dir"]].drop_duplicates()
    seed_to_log = {}
    for _, r in tmp.iterrows():
        try:
            seed = int(r["seed"])
        except Exception:
            continue
        log_dir = _resolve_existing_path(str(r.get("log_dir", "") or ""))
        if not log_dir:
            continue
        seed_to_log[seed] = log_dir

    if not seed_to_log:
        return

    series = []
    for seed, log_dir in sorted(seed_to_log.items()):
        monitor_path = os.path.join(log_dir, "monitor.csv")
        if not os.path.exists(monitor_path):
            continue
        try:
            m = pd.read_csv(monitor_path, comment="#")
        except Exception:
            continue
        if m.empty or "r" not in m.columns or "l" not in m.columns:
            continue
        steps = m["l"].astype(float).cumsum().to_numpy()
        rewards = m["r"].astype(float).to_numpy()
        # simple smoothing in episode space
        window = 50
        if len(rewards) >= window:
            rewards_sm = (
                pd.Series(rewards)
                .rolling(window, min_periods=window)
                .mean()
                .bfill()
                .to_numpy()
            )
        else:
            rewards_sm = rewards
        series.append((seed, steps, rewards_sm))

    if not series:
        return

    # Build a common grid for averaging
    max_t = min(float(s[1].max()) for s in series)
    if not np.isfinite(max_t) or max_t <= 0:
        return
    grid = np.linspace(0.0, max_t, 200)
    ys = []
    for _seed, steps, rewards in series:
        if len(rewards) == 0:
            continue
        y = np.interp(grid, steps, rewards, left=float(rewards[0]), right=float(rewards[-1]))
        ys.append(y)
    Y = np.vstack(ys)
    y_mean = np.nanmean(Y, axis=0)
    y_std = np.nanstd(Y, axis=0)

    method = str(df_results["method"].iloc[0]) if "method" in df_results.columns else "method"
    plt.figure("Training curve")
    for seed, steps, rewards in series:
        plt.plot(steps, rewards, alpha=0.25, linewidth=1.0, label=f"seed {seed}")
    plt.plot(grid, y_mean, color="black", linewidth=2.0, label="mean")
    plt.fill_between(grid, y_mean - y_std, y_mean + y_std, color="black", alpha=0.15)
    plt.xlabel("Timesteps (from monitor episode lengths)")
    plt.ylabel("Episode return (rolling mean)")
    plt.title(f"Training curve: {method}")
    # Keep legend readable: only show mean
    plt.legend(handles=[Line2D([0], [0], color="black", lw=2, label="mean")])
    plt.grid(True)
    plt.savefig(out.plot_path("training_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _extract_doraemon_logs(df: pd.DataFrame) -> Dict[int, str]:
    if "doraemon_log_csv" not in df.columns:
        return {}
    if "seed" not in df.columns:
        return {}

    out: Dict[int, str] = {}
    tmp = df[["seed", "doraemon_log_csv"]].drop_duplicates()
    for _, r in tmp.iterrows():
        try:
            seed = int(r["seed"])
        except Exception:
            continue
        path = str(r.get("doraemon_log_csv", "") or "").strip()
        if not path:
            continue
        out[seed] = path
    return out


def _compute_doraemon_stats(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if df.empty or "timesteps" not in df.columns or "stats_json" not in df.columns:
        return pd.DataFrame()

    rows = []
    for _, row in df.iterrows():
        try:
            stats = json.loads(str(row["stats_json"]))
        except Exception:
            continue

        raw_update_type = stats.get("update_type", None)
        norm_update_type = normalize_update_type(raw_update_type)

        # stats keys from custom_hopper: g_new, entropy_new, alpha, etc.
        rows.append({
            "timesteps": float(row["timesteps"]),
            "episode": float(row["episode"]) if "episode" in df.columns and pd.notna(row.get("episode", None)) else float("nan"),
            "update": float(row["update"]) if "update" in df.columns and pd.notna(row.get("update", None)) else float("nan"),
            "g_est": float(stats.get("g_new", 0.0)),
            "entropy": float(stats.get("entropy_new", 0.0)),
            "kl_new_old": float(stats.get("kl_new_old", float("nan"))),
            "alpha": float(stats.get("alpha", 0.0)),
            "beta_mean": float(stats.get("beta_mean", float("nan"))),
            "beta_init": float(stats.get("beta_init", float("nan"))),
            "a_mean": float(stats.get("a_mean", float("nan"))),
            "b_mean": float(stats.get("b_mean", float("nan"))),
            "update_type": str(raw_update_type) if raw_update_type is not None else "",
            "update_type_norm": str(norm_update_type),
        })
    return pd.DataFrame(rows)


def _plot_doraemon_evolution(df_results: pd.DataFrame, out: OutputPaths, results_csv_path: str) -> None:
    seed_to_path = _extract_doraemon_logs(df_results)
    if not seed_to_path:
        return

    # Resolve paths
    items: List[Tuple[int, str]] = []
    results_dir = os.path.dirname(os.path.abspath(results_csv_path))

    def _resolve_existing_path(raw: str) -> str:
        raw = str(raw).strip()
        if not raw:
            return ""
        candidates = []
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

    for seed, path in seed_to_path.items():
        p = _resolve_existing_path(path)
        if p:
            items.append((seed, p))

    if not items:
        return

    data_by_seed = []
    for seed, csv_path in items:
        d = _compute_doraemon_stats(csv_path)
        if d.empty:
            continue
        d["seed"] = int(seed)
        data_by_seed.append(d)

    if not data_by_seed:
        return

    plot_dir, table_dir = ensure_named_subdirs(out, "doraemon_evolution")

    all_d = pd.concat(data_by_seed, ignore_index=True)
    try:
        if "seed" in all_d.columns and "update" in all_d.columns and np.isfinite(all_d["update"]).any():
            all_d = all_d.sort_values(["seed", "update", "timesteps"], kind="mergesort")
        elif "seed" in all_d.columns:
            all_d = all_d.sort_values(["seed", "timesteps"], kind="mergesort")
    except Exception:
        pass
    all_d.to_csv(os.path.join(table_dir, "doraemon_stats_by_seed.csv"), index=False)

    # Mean over seeds
    mean_d = (
        all_d.groupby("timesteps", as_index=False)
        .agg(
            g_est=("g_est", "mean"),
            g_std=("g_est", "std"),
            entropy=("entropy", "mean"),
            entropy_std=("entropy", "std"),
            alpha=("alpha", "mean"),
            beta_mean=("beta_mean", "mean"),
            beta_init=("beta_init", "mean"),
        )
        .sort_values("timesteps")
    )

    mean_u = None
    if "update" in all_d.columns:
        try:
            tmp_u = all_d[np.isfinite(all_d["update"])].copy()
            if not tmp_u.empty:
                tmp_u["update"] = tmp_u["update"].astype(int)
                mean_u = (
                    tmp_u.groupby("update", as_index=False)
                    .agg(
                        g_est=("g_est", "mean"),
                        g_std=("g_est", "std"),
                        entropy=("entropy", "mean"),
                        entropy_std=("entropy", "std"),
                        alpha=("alpha", "mean"),
                        beta_mean=("beta_mean", "mean"),
                        beta_init=("beta_init", "mean"),
                    )
                    .sort_values("update")
                )
        except Exception:
            mean_u = None

    # If we have an update index, prefer it as x-axis (avoids ambiguity when multiple rows share the same timesteps).
    x_df = mean_u if (mean_u is not None and not mean_u.empty) else mean_d
    x_col = "update" if (mean_u is not None and not mean_u.empty) else "timesteps"
    x_label = "DORAEMON update index" if x_col == "update" else "Timesteps"

    # Plot G vs Alpha
    plt.figure()
    plt.plot(x_df[x_col], x_df["g_est"], label="Est Success G(phi)", color="blue")
    plt.fill_between(x_df[x_col], x_df["g_est"]-x_df["g_std"], x_df["g_est"]+x_df["g_std"], color="blue", alpha=0.15)
    plt.plot(x_df[x_col], x_df["alpha"], label="Constraint Alpha", color="red", linestyle="--")
    plt.xlabel(x_label)
    plt.ylabel("Probability")
    plt.title("DORAEMON Success Probability (Mean ± Std)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plot_dir, "success_evolution.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Keep the timesteps version too when we are using update as primary.
    if x_col == "update" and not mean_d.empty:
        plt.figure()
        plt.plot(mean_d["timesteps"], mean_d["g_est"], label="Est Success G(phi)", color="blue")
        plt.fill_between(mean_d["timesteps"], mean_d["g_est"]-mean_d["g_std"], mean_d["g_est"]+mean_d["g_std"], color="blue", alpha=0.15)
        plt.plot(mean_d["timesteps"], mean_d["alpha"], label="Constraint Alpha", color="red", linestyle="--")
        plt.xlabel("Timesteps")
        plt.ylabel("Probability")
        plt.title("DORAEMON Success Probability vs Timesteps (Mean ± Std)")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(plot_dir, "success_evolution_by_timesteps.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Plot Entropy
    plt.figure()
    plt.plot(x_df[x_col], x_df["entropy"], label="Entropy H(phi)", color="green")
    plt.fill_between(x_df[x_col], x_df["entropy"]-x_df["entropy_std"], x_df["entropy"]+x_df["entropy_std"], color="green", alpha=0.15)
    plt.xlabel(x_label)
    plt.ylabel("Entropy (nats)")
    plt.title("DORAEMON Entropy Evolution (Mean ± Std)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plot_dir, "entropy_evolution.png"), dpi=150, bbox_inches="tight")
    plt.close()

    if x_col == "update" and not mean_d.empty:
        plt.figure()
        plt.plot(mean_d["timesteps"], mean_d["entropy"], label="Entropy H(phi)", color="green")
        plt.fill_between(mean_d["timesteps"], mean_d["entropy"]-mean_d["entropy_std"], mean_d["entropy"]+mean_d["entropy_std"], color="green", alpha=0.15)
        plt.xlabel("Timesteps")
        plt.ylabel("Entropy (nats)")
        plt.title("DORAEMON Entropy Evolution vs Timesteps (Mean ± Std)")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(plot_dir, "entropy_evolution_by_timesteps.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Plot Alpha and Beta evolution (beta = mean Beta concentration)
    if "beta_mean" in x_df.columns and np.isfinite(x_df["beta_mean"]).any():
        fig, ax1 = plt.subplots()
        ax1.plot(x_df[x_col], x_df["alpha"], color="red", linestyle="--", label="alpha")
        ax1.set_xlabel(x_label)
        ax1.set_ylabel("Alpha", color="red")
        ax1.tick_params(axis="y", labelcolor="red")

        ax2 = ax1.twinx()
        ax2.plot(x_df[x_col], x_df["beta_mean"], color="purple", label="beta (mean)")
        ax2.set_ylabel("Beta (mean)", color="purple")
        ax2.tick_params(axis="y", labelcolor="purple")

        title = "DORAEMON alpha/beta evolution"
        try:
            bi = float(x_df["beta_init"].dropna().iloc[0])
            if np.isfinite(bi):
                title += f" (beta_init={bi:g})"
        except Exception:
            pass
        plt.title(title)
        fig.tight_layout()
        plt.savefig(os.path.join(plot_dir, "alpha_beta_evolution.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    if x_col == "update" and "beta_mean" in mean_d.columns and np.isfinite(mean_d["beta_mean"]).any():
        fig, ax1 = plt.subplots()
        ax1.plot(mean_d["timesteps"], mean_d["alpha"], color="red", linestyle="--", label="alpha")
        ax1.set_xlabel("Timesteps")
        ax1.set_ylabel("Alpha", color="red")
        ax1.tick_params(axis="y", labelcolor="red")

        ax2 = ax1.twinx()
        ax2.plot(mean_d["timesteps"], mean_d["beta_mean"], color="purple", label="beta (mean)")
        ax2.set_ylabel("Beta (mean)", color="purple")
        ax2.tick_params(axis="y", labelcolor="purple")

        title = "DORAEMON alpha/beta evolution vs timesteps"
        try:
            bi = float(mean_d["beta_init"].dropna().iloc[0])
            if np.isfinite(bi):
                title += f" (beta_init={bi:g})"
        except Exception:
            pass
        plt.title(title)
        fig.tight_layout()
        plt.savefig(os.path.join(plot_dir, "alpha_beta_evolution_by_timesteps.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Plot Entropy vs KL(new||old) scatter (per-update/per-seed).
    if "kl_new_old" in all_d.columns:
        try:
            d_sc = all_d[np.isfinite(all_d["kl_new_old"]) & np.isfinite(all_d["entropy"])].copy()
        except Exception:
            d_sc = pd.DataFrame()

        if not d_sc.empty:
            plt.figure()

            if "update_type_norm" in d_sc.columns and d_sc["update_type_norm"].astype(str).str.len().gt(0).any():
                order = [
                    "entropy_max",
                    "entropy_max_from_backup",
                    "backup",
                    "backup_only",
                    "no_update",
                    "unknown",
                ]
                color_map = {
                    "entropy_max": "tab:blue",
                    "entropy_max_from_backup": "tab:cyan",
                    "backup": "tab:orange",
                    "backup_only": "tab:red",
                    "no_update": "tab:gray",
                    "unknown": "tab:purple",
                }
                label_map = {
                    "entropy_max": "Entropy-max update (main step)",
                    "entropy_max_from_backup": "Entropy-max from backup",
                    "backup": "Backup-assisted update",
                    "backup_only": "Backup-only / recovery",
                    "no_update": "No update",
                    "unknown": "Unknown (log mismatch)",
                }

                for k in order:
                    sub = d_sc[d_sc["update_type_norm"] == k]
                    if sub.empty:
                        continue
                    plt.scatter(
                        sub["kl_new_old"],
                        sub["entropy"],
                        s=12,
                        alpha=0.45,
                        color=color_map.get(k, "black"),
                        label=label_map.get(k, k),
                    )
                plt.legend(markerscale=1.2, frameon=True)
            else:
                plt.scatter(d_sc["kl_new_old"], d_sc["entropy"], s=12, alpha=0.45, color="black")

            plt.xlabel("KL(new || old)")
            plt.ylabel("Entropy H(phi)")
            plt.title("DORAEMON Entropy vs KL(new||old)")
            plt.grid(True)
            plt.savefig(os.path.join(plot_dir, "entropy_vs_kl.png"), dpi=150, bbox_inches="tight")
            plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True, help="Path to results.csv")
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help=(
            "Report root folder. Outputs are written to <outdir>/plots and <outdir>/tables. "
            "Defaults to <results_dir>/report. "
            "If the folder already contains outputs, a unique suffix is added to avoid overwriting."
        ),
    )
    parser.add_argument(
        "--no_range_plots",
        action="store_true",
        help="Disable DR range-evolution plots even if range_log_csv exists.",
    )
    parser.add_argument(
        "--return_metric",
        choices=["median", "mean"],
        default="median",
        help="Return statistic to plot/report (paper-style default: median).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Generate extra diagnostic plots/tables (AUC, normalized, drop, worst-case, DR/DORAEMON evolution).",
    )
    args = parser.parse_args()

    if args.outdir is None:
        args.outdir = os.path.join(os.path.dirname(os.path.abspath(args.results)), "report")

    apply_paper_style()

    # Avoid overwriting if the folder already contains plot artifacts.
    out = OutputPaths.for_outdir(args.outdir)
    expected_files = {
        os.path.join(out.root, "summary_table.csv"),
        os.path.join(out.plots, "return_vs_gap.png"),
        os.path.join(out.plots, "success_vs_gap.png"),
    }
    if args.full:
        expected_files |= {
            os.path.join(out.plots, "perf_vs_gap_normalized.png"),
            os.path.join(out.plots, "drop_vs_gap.png"),
            os.path.join(out.tables, "auc_table.csv"),
            os.path.join(out.plots, "robustness_auc.png"),
            os.path.join(out.tables, "agg_perf_vs_gap.csv"),
            os.path.join(out.plots, "barplot_worst_case.png"),
            os.path.join(out.tables, "avg_target1to5.csv"),
        }

    if os.path.isdir(args.outdir) and any(os.path.exists(p) for p in expected_files):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"plots_{ts}_{os.getpid()}_{secrets.token_hex(2)}"
        args.outdir = f"{args.outdir}__{suffix}"

    out = OutputPaths.for_outdir(args.outdir)
    ensure_output_dirs(out)

    df = pd.read_csv(args.results)
    # sanity
    if df.empty:
        print("Empty results.")
        return

    # Choose return column (default: median return)
    return_col = "median_return" if args.return_metric == "median" else "mean_return"
    if return_col not in df.columns and return_col == "median_return":
        return_col = "mean_return"

    # Record success threshold (J_LB)
    global_success_threshold = None
    if "success_return_threshold" in df.columns:
        uniq = [float(v) for v in df["success_return_threshold"].dropna().unique().tolist()]
        uniq = sorted(set(uniq))
        if len(uniq) == 1:
            global_success_threshold = float(uniq[0])

    # Aggregate across seeds
    agg_r = _agg_across_seeds_col(df, return_col)
    agg_r["mean_pm_std"] = agg_r.apply(
        lambda r: f"{r['mean']:.1f} ± {0.0 if np.isnan(r['std']) else r['std']:.1f}",
        axis=1,
    )

    table_r = agg_r.pivot(index="method", columns="gap_level", values="mean_pm_std").sort_index()
    table_r.columns = [f"return_gap{int(c)}" for c in table_r.columns]

    if "success_rate" in df.columns:
        agg_s = _agg_across_seeds_col(df, "success_rate")
        agg_s["mean_pm_std"] = agg_s.apply(
            lambda r: f"{r['mean']:.3f} ± {0.0 if np.isnan(r['std']) else r['std']:.3f}",
            axis=1,
        )
        table_s = agg_s.pivot(index="method", columns="gap_level", values="mean_pm_std").sort_index()
        table_s.columns = [f"success_gap{int(c)}" for c in table_s.columns]
        table = table_r.join(table_s, how="outer")
    else:
        table = table_r

    table.to_csv(os.path.join(out.root, "summary_table.csv"))
    print("[saved] summary_table.csv")

    # Always include a training curve for the method (from monitor.csv)
    _plot_training_curve(df, out, args.results)
    if os.path.exists(out.plot_path("training_curve.png")):
        print("[saved] training_curve.png")

    note_lines = []
    note_lines.append(f"results: {os.path.abspath(args.results)}")
    note_lines.append(f"return_metric: {args.return_metric} (column used: {return_col})")
    note_lines.append(f"mode: {'full' if args.full else 'paper'}")
    if global_success_threshold is not None:
        note_lines.append(f"J_LB (success_return_threshold): {global_success_threshold:g}")
        note_lines.append("success(tau) = 1{ R(tau) >= J_LB }")
    with open(os.path.join(out.root, "README_plots.txt"), "w") as f:
        f.write("\n".join(note_lines) + "\n")

    # 2) Curves
    methods = sorted(df["method"].unique().tolist())
    gaps = sorted(df["gap_level"].unique().tolist())

    plt.figure("Return vs gap")
    for m in methods:
        d = agg_r[agg_r["method"] == m].sort_values("gap_level")
        x = d["gap_level"].to_numpy()
        y = d["mean"].to_numpy()
        s2 = np.nan_to_num(d["std"].to_numpy(), nan=0.0)
        color = _METHOD_COLORS.get(m, None)
        plt.plot(x, y, label=m, **_method_kwargs(m))
        plt.fill_between(x, y - s2, y + s2, alpha=0.15, color=color)
    plt.xlabel("Gap level (0=source, 5=worst target)")
    ylabel = "Median return" if return_col == "median_return" else "Mean return"
    plt.ylabel(f"{ylabel} (mean±std across seeds)")
    plt.title(f"{ylabel} vs gap")
    plt.xticks(gaps)
    plt.legend()
    plt.savefig(out.plot_path("return_vs_gap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[saved] return_vs_gap.png")

    if "success_rate" in df.columns:
        agg_s = _agg_across_seeds_col(df, "success_rate")
        plt.figure("Success vs gap")
        for m in methods:
            d = agg_s[agg_s["method"] == m].sort_values("gap_level")
            x = d["gap_level"].to_numpy()
            y = d["mean"].to_numpy()
            s2 = np.nan_to_num(d["std"].to_numpy(), nan=0.0)
            color = _METHOD_COLORS.get(m, None)
            plt.plot(x, y, label=m, **_method_kwargs(m))
            plt.fill_between(x, y - s2, y + s2, alpha=0.15, color=color)
        plt.xlabel("Gap level (0=source, 5=worst target)")
        plt.ylabel("Success rate (return >= J_LB)")
        plt.title("Success rate vs gap")
        plt.xticks(gaps)
        plt.ylim(-0.05, 1.05)
        plt.legend()
        plt.savefig(out.plot_path("success_vs_gap.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("[saved] success_vs_gap.png")

    if args.full:
        # 2b) Normalized curve + drop curve
        plt.figure("Normalized robustness curve")
        for m in methods:
            d = agg_r[agg_r["method"] == m].sort_values("gap_level")
            base = d[d["gap_level"] == 0]
            if len(base) == 0:
                continue
            base_val = float(base["mean"].values[0])
            x = d["gap_level"].to_numpy()
            y = d["mean"].to_numpy() / max(1e-9, base_val)
            plt.plot(x, y, label=m, **_method_kwargs(m))
        plt.xlabel("Gap level (0=source, 5=worst target)")
        plt.ylabel("Normalized return (gap0 = 1.0)")
        plt.title("Robustness profile (normalized)")
        plt.xticks(gaps)
        plt.legend()
        plt.savefig(out.plot_path("perf_vs_gap_normalized.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("[saved] perf_vs_gap_normalized.png")

        plt.figure("Drop vs gap")
        for m in methods:
            d = agg_r[agg_r["method"] == m].sort_values("gap_level")
            base = d[d["gap_level"] == 0]
            if len(base) == 0:
                continue
            base_val = float(base["mean"].values[0])
            x = d["gap_level"].to_numpy()
            y = base_val - d["mean"].to_numpy()
            plt.plot(x, y, label=m, **_method_kwargs(m))
        plt.xlabel("Gap level (0..5)")
        plt.ylabel("Return drop vs gap0")
        plt.title("Generalization drop")
        plt.xticks(gaps)
        plt.legend()
        plt.savefig(out.plot_path("drop_vs_gap.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("[saved] drop_vs_gap.png")

    if args.full:
        # 2c) AUC over gap + tables
        auc_rows = []
        for m in methods:
            d = agg_r[agg_r["method"] == m].sort_values("gap_level")
            x = d["gap_level"].to_numpy(dtype=float)
            y = d["mean"].to_numpy(dtype=float)
            auc_rows.append((m, auc_trapz(x, y)))

        auc_df = pd.DataFrame(auc_rows, columns=["method", "auc_return"]).sort_values("auc_return", ascending=False)
        auc_df.to_csv(out.table_path("auc_table.csv"), index=False)
        print("[saved] auc_table.csv")

        plt.figure("AUC robustness")
        plt.bar(auc_df["method"].to_numpy(), auc_df["auc_return"].to_numpy())
        plt.xlabel("Method")
        plt.ylabel("AUC of return vs gap")
        plt.title("Robustness summary (AUC)")
        plt.xticks(rotation=30, ha="right")
        plt.savefig(out.plot_path("robustness_auc.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("[saved] robustness_auc.png")

        # keep a numeric agg table too
        agg_out = agg_r.rename(columns={"mean": "mean_return", "std": "std_across_seeds"})
        agg_out.to_csv(out.table_path("agg_perf_vs_gap.csv"), index=False)
        print("[saved] agg_perf_vs_gap.csv")

    if args.full:
        # 3) Worst-case barplot (gap=5)
        if 5 in gaps:
            d5 = agg_r[agg_r["gap_level"] == 5].sort_values("mean", ascending=False)
            plt.figure("Worst-case comparison (gap=5)")
            plt.bar(d5["method"].to_numpy(), d5["mean"].to_numpy())
            plt.ylabel("Return (mean across seeds)")
            plt.title("Worst-case target performance (gap=5)")
            plt.xticks(rotation=30, ha="right")
            plt.savefig(out.plot_path("barplot_worst_case.png"), dpi=150, bbox_inches="tight")
            plt.close()
            print("[saved] barplot_worst_case.png")

    if args.full:
        # 4) average performance over targets 1...5
        target_df = df[df["gap_level"].between(1, 5)]
        if not target_df.empty and return_col in target_df.columns:
            tmp = (
                target_df.groupby(["method", "seed"], as_index=False)[return_col]
                .mean()
                .groupby("method", as_index=False)
                .agg(mean=(return_col, "mean"), std=(return_col, "std"))
            )
            tmp["mean_pm_std"] = tmp.apply(
                lambda r: f"{r['mean']:.1f} ± {0.0 if np.isnan(r['std']) else r['std']:.1f}",
                axis=1,
            )
            tmp.to_csv(out.table_path("avg_target1to5.csv"), index=False)
            print("[saved] avg_target1to5.csv")

    # DR / method-specific evolutions
    dr_methods = set(str(x) for x in df.get("dr_method", pd.Series([], dtype=str)).dropna().unique().tolist())
    is_adr = any(m.startswith("adr") for m in dr_methods)
    is_doraemon = any(m == "doraemon" for m in dr_methods)

    if not args.no_range_plots and (args.full or is_adr):
        _plot_range_evolution(df, out, args.results)
        if is_adr:
            _plot_adr_expand_shrink(df, out, args.results)

    if args.full or is_doraemon:
        _plot_doraemon_evolution(df, out, args.results)

    print("[DONE] report in:", out.root)


if __name__ == "__main__":
    main()
