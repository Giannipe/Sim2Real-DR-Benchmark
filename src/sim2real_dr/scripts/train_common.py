"""
Shared training utilities for all methods (No-DR, UDR, CDR, ADR-simple, ADR-paper, DORAEMON).

Provides:
- make_env(): creates env, wraps with Monitor, applies DR (set_dr) on source.
- ModelConfig + create_model(): PPO or SAC.
- EpisodeFeedbackWrapper: sends adaptive-DR feedback before VecEnv auto-reset.
- DoraemonLogCallback: logs DORAEMON internal stats (G, H, alpha) to CSV.
- train(): trains and prints final DR ranges/diagnostics + saves plots.
- evaluate_on_env_id(): evaluate helper.
- plot_learning_curve_from_monitor(): learning curve plot.
- plot_adr_success_history(): ADR score vs episode.
- plot_doraemon_diagnostics(): DORAEMON success/entropy diagnostic plots.
"""

from __future__ import annotations

import os
import time
import datetime
import secrets
import csv
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Literal, List

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.results_plotter import load_results, ts2xy

from sim2real_dr.episode_feedback import EpisodeFeedbackWrapper

AlgoName = Literal["ppo", "sac"]


def default_run_id(prefix: Optional[str] = None) -> str:
    """Generate a short unique id suitable for folder names."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    pid = os.getpid()
    rnd = secrets.token_hex(2)
    if prefix:
        return f"{prefix}_{ts}_{pid}_{rnd}"
    return f"{ts}_{pid}_{rnd}"


# Canonical artifact layout used across all scripts.
RUNS_ROOT = "./runs"
TMP_ROOT = os.path.join(RUNS_ROOT, "tmp")
MODELS_ROOT = os.path.join(RUNS_ROOT, "models")
BENCH_ROOT = os.path.join(RUNS_ROOT, "bench")


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def default_dr_config_path(task: str, method: str) -> str | None:
    """Return default JSON config path for (task, method) if it exists."""
    candidate = PROJECT_ROOT / "configs" / str(task) / f"{method}.json"
    if candidate.exists():
        return str(candidate)
    return None


def load_json_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def load_dr_config_auto(
    *,
    task: str,
    method: str,
    override_path: Optional[str] = None,
    fallback: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load DR config with consistent precedence.

    Priority:
    1) override_path (if provided)
    2) configs/<task>/<method>.json (if exists)
    3) fallback (if provided)
    """
    if override_path:
        return load_json_config(override_path)
    default_path = default_dr_config_path(task, method)
    if default_path is not None:
        return load_json_config(default_path)
    return dict(fallback) if fallback else {}


def run_log_root(task: str, method: str, run_key: Optional[str] = None) -> str:
    """Return the root folder for logs/monitors for one run.

    Layout: runs/tmp/<task>/<method>/<run_key>/...
    """
    base = os.path.join(TMP_ROOT, str(task), str(method))
    return os.path.join(base, run_key) if run_key else base


def run_model_root(method: str, task: str, run_key: Optional[str] = None) -> str:
    """Return the root folder for saved models for one run.

    Layout: runs/models/<method>/<task>/<run_key>/...
    """
    base = os.path.join(MODELS_ROOT, str(method), str(task))
    return os.path.join(base, run_key) if run_key else base


def join_run_dir(base_dir: str, run_id: Optional[str]) -> str:
    """Append run_id to base_dir if provided, keeping base_dir semantics."""
    if run_id:
        return os.path.join(base_dir, run_id)
    return base_dir


def set_global_seeds(seed: int) -> None:
    if seed is None or seed <= 0:
        return
    np.random.seed(seed)


def _apply_dr_if_possible(env: gym.Env, method: str, config: Optional[Dict[str, Any]]) -> None:
    unwrapped = env.unwrapped
    if hasattr(unwrapped, "set_dr") and callable(getattr(unwrapped, "set_dr")):
        unwrapped.set_dr(method=method, config=config or {})
        return


def make_env(
    env_id: str,
    log_dir: str,
    seed: int = 0,
    dr_method: str = "none",
    dr_config: Optional[Dict[str, Any]] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    os.makedirs(log_dir, exist_ok=True)
    env = gym.make(env_id, render_mode=render_mode)
    _apply_dr_if_possible(env, method=dr_method, config=dr_config)

    # DummyVecEnv resets terminated environments before SB3 step callbacks run.
    # Adaptive methods must receive the return while the just-finished episode's
    # DR sample and ADR boundary metadata are still active.
    if dr_method in {"adr_simple", "adr_paper", "doraemon"}:
        env = EpisodeFeedbackWrapper(env)

    env = Monitor(env, log_dir)

    if seed and seed > 0:
        try:
            env.reset(seed=seed)
        except TypeError:
            pass
        try:
            env.action_space.seed(seed)
        except Exception:
            pass

    return env


@dataclass
class ModelConfig:
    algo: AlgoName = "ppo"
    learning_rate: float = 3e-4
    seed: int = 0
    verbose: int = 1

    # PPO
    n_steps: int = 2048
    batch_size: int = 128
    clip_range: float = 0.2
    gamma: float = 0.99

    # SAC
    buffer_size: int = 200_000
    sac_batch_size: int = 256
    tau: float = 0.005
    gradient_steps: int = -1
    ent_coef: str | float = "auto"
    train_freq: Tuple[int, str] = (1, "step")

    # Optional SB3 policy kwargs (e.g., network architecture).
    # If None, task defaults may be applied in create_model().
    policy_kwargs: Optional[Dict[str, Any]] = None


def _is_humanoid_env(env: gym.Env) -> bool:
    try:
        spec = getattr(env, "spec", None)
        if spec is not None and "Humanoid" in str(getattr(spec, "id", "")):
            return True
    except Exception:
        pass
    try:
        unwrapped = getattr(env, "unwrapped", env)
        spec = getattr(unwrapped, "spec", None)
        if spec is not None and "Humanoid" in str(getattr(spec, "id", "")):
            return True
    except Exception:
        pass
    return "CustomHumanoid" in env.__class__.__name__


def _default_policy_kwargs(cfg: ModelConfig, env: gym.Env) -> Dict[str, Any] | None:
    """Return better defaults for harder tasks (Humanoid), otherwise None.

    SB3's default MLP (64x64) is often too small for Humanoid and can stall
    at low returns (short survival). We keep Hopper unchanged.
    """

    if not _is_humanoid_env(env):
        return None

    # If the caller provided policy_kwargs, respect it.
    if cfg.policy_kwargs is not None:
        return cfg.policy_kwargs

    if cfg.algo == "ppo":
        # SB3 expects a dict for separate pi/vf nets.
        return {"net_arch": {"pi": [256, 256], "vf": [256, 256]}}
    if cfg.algo == "sac":
        return {"net_arch": [256, 256]}
    return None


def create_model(cfg: ModelConfig, env: gym.Env) -> BaseAlgorithm:
    policy_kwargs = _default_policy_kwargs(cfg, env)
    if cfg.algo == "ppo":
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=cfg.learning_rate,
            n_steps=cfg.n_steps,
            batch_size=cfg.batch_size,
            clip_range=cfg.clip_range,
            gamma=cfg.gamma,
            seed=cfg.seed if cfg.seed > 0 else None,
            policy_kwargs=policy_kwargs,
            verbose=cfg.verbose,
        )
    if cfg.algo == "sac":
        return SAC(
            "MlpPolicy",
            env,
            learning_rate=cfg.learning_rate,
            buffer_size=cfg.buffer_size,
            batch_size=cfg.sac_batch_size,
            tau=cfg.tau,
            gradient_steps=cfg.gradient_steps,
            ent_coef=cfg.ent_coef,
            train_freq=cfg.train_freq,
            gamma=cfg.gamma,
            seed=cfg.seed if cfg.seed > 0 else None,
            policy_kwargs=policy_kwargs,
            verbose=cfg.verbose,
        )
    raise ValueError(f"Unsupported algo: {cfg.algo}")


class RangeLogCallback(BaseCallback):
    """Periodically log env.unwrapped.get_dr_ranges() during training to a CSV file.
    """

    def __init__(self, out_csv_path: str, log_freq_steps: int = 10_000, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.out_csv_path = out_csv_path
        self.log_freq_steps = int(max(1, log_freq_steps))
        self._last_logged_step = 0
        self._fieldnames = ["timesteps", "ranges_json"]

    def _on_training_start(self) -> None:
        # create folder
        os.makedirs(os.path.dirname(self.out_csv_path), exist_ok=True) if os.path.dirname(self.out_csv_path) else None

        # write header
        with open(self.out_csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames)
            w.writeheader()

        self._last_logged_step = 0

    def _log_ranges(self) -> None:
        # grab env0
        try:
            env0 = self.training_env.envs[0]
        except Exception:
            env0 = self.training_env

        unwrapped = getattr(env0, "unwrapped", env0)
        ranges = {}
        if hasattr(unwrapped, "get_dr_ranges") and callable(getattr(unwrapped, "get_dr_ranges")):
            try:
                ranges = unwrapped.get_dr_ranges()
            except Exception:
                ranges = {}

        try:
            ranges_json = json.dumps(ranges, sort_keys=True)
        except Exception:
            # fallback if ranges contains non-serializable stuff
            ranges_json = str(ranges)

        with open(self.out_csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames)
            w.writerow({"timesteps": int(self.num_timesteps), "ranges_json": ranges_json})

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_logged_step) >= self.log_freq_steps:
            self._log_ranges()
            self._last_logged_step = int(self.num_timesteps)
        return True


class DoraemonLogCallback(BaseCallback):
    """
    Periodically logs DORAEMON internal stats (G, H, alpha, etc.) to a CSV file.
    """

    def __init__(self, out_csv_path: str, log_freq_steps: int = 10_000, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.out_csv_path = out_csv_path
        self.log_freq_steps = int(max(1, log_freq_steps))
        self._last_logged_step = 0
        self._last_update_written = 0
        self._fieldnames = ["timesteps", "episode", "update", "stats_json"]

    def _on_training_start(self) -> None:
        os.makedirs(os.path.dirname(self.out_csv_path), exist_ok=True) if os.path.dirname(self.out_csv_path) else None
        with open(self.out_csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames)
            w.writeheader()
        self._last_logged_step = 0
        self._last_update_written = 0

    def _log_stats(self) -> None:
        try:
            env0 = self.training_env.envs[0]
        except Exception:
            env0 = self.training_env

        unwrapped = getattr(env0, "unwrapped", env0)
        # We rely on get_doraemon_log() to return the history.
        # We write all *new* entries since the last write (one row per update).
        if hasattr(unwrapped, "get_doraemon_log") and callable(getattr(unwrapped, "get_doraemon_log")):
            try:
                full_log = unwrapped.get_doraemon_log()
                if not full_log:
                    return
            except Exception:
                return

        start_idx = int(max(0, self._last_update_written))
        if start_idx >= len(full_log):
            # Nothing new (or log was reset). Align index.
            self._last_update_written = len(full_log)
            return

        new_entries = full_log[start_idx:]
        self._last_update_written = len(full_log)

        with open(self.out_csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames)
            for stats in new_entries:
                if not stats:
                    continue

                # serialize
                try:
                    stats_json = json.dumps(stats, sort_keys=True)
                except Exception:
                    stats_json = str(stats)

                def _safe_int(x):
                    try:
                        return int(x)
                    except Exception:
                        return ""

                w.writerow(
                    {
                        "timesteps": int(self.num_timesteps),
                        "episode": _safe_int(stats.get("episode", "")),
                        "update": _safe_int(stats.get("update", "")),
                        "stats_json": stats_json,
                    }
                )

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_logged_step) >= self.log_freq_steps:
            self._log_stats()
            self._last_logged_step = int(self.num_timesteps)
        return True


def evaluate_on_env_id(
    model: BaseAlgorithm,
    env_id: str,
    n_eval_episodes: int,
    seed: int = 0,
    deterministic: bool = True,
    render: bool = False,
    log_dir: Optional[str] = None,
    return_episode_rewards: bool = False,
):
    if log_dir is None:
        log_dir = os.path.join(TMP_ROOT, "eval", f"pid_{os.getpid()}")
    env = make_env(
        env_id=env_id,
        log_dir=log_dir,
        seed=seed,
        dr_method="none",
        dr_config={},
        render_mode="human" if render else None,
    )

    try:
        ep_rewards, ep_lens = evaluate_policy(
            model,
            env,
            n_eval_episodes=n_eval_episodes,
            deterministic=deterministic,
            render=render,
            return_episode_rewards=True,
        )
    finally:
        # Always close, even on KeyboardInterrupt during render.
        try:
            env.close()
        except Exception:
            pass
    mean_r = float(np.mean(ep_rewards))
    std_r = float(np.std(ep_rewards))
    mean_len = float(np.mean(ep_lens))
    if return_episode_rewards:
        return mean_r, std_r, mean_len, list(ep_rewards), list(ep_lens)
    return mean_r, std_r, mean_len


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if len(values) < window:
        return values
    w = np.repeat(1.0, window) / window
    return np.convolve(values, w, "valid")


def plot_learning_curve_from_monitor(
    log_dir: str,
    title: str,
    window: int = 50,
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    try:
        x, y = ts2xy(load_results(log_dir), "timesteps")
    except Exception as e:
        print(f"[plot] Could not load results from {log_dir}: {e}")
        return

    if len(y) == 0:
        print(f"[plot] Empty results in {log_dir}")
        return

    y_s = moving_average(np.array(y, dtype=float), window=window)
    x_s = np.array(x, dtype=float)[len(x) - len(y_s) :]

    plt.figure(title)
    plt.plot(x_s, y_s)
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward (smoothed)")
    plt.title(title)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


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


def plot_adr_success_history(
    adr_log: List[Dict[str, Any]],
    title: str,
    save_path: str,
    show: bool = False,
) -> None:
    if not adr_log:
        return

    episodes = np.array([int(e.get("episode", i + 1)) for i, e in enumerate(adr_log)], dtype=int)
    scores = np.array([float(e.get("score", 0.0)) for e in adr_log], dtype=float)
    success_vals = [e.get("success", None) for e in adr_log]

    colors = []
    for s in success_vals:
        if s is True:
            colors.append("green")
        elif s is False:
            colors.append("red")
        else:
            colors.append("gray")

    plt.figure(title)
    plt.scatter(episodes, scores, c=colors, s=10, alpha=0.8)
    plt.xlabel("Episode")
    plt.ylabel("ADR score")
    plt.title(title)

    first = adr_log[0]
    if "success_threshold" in first:
        thr = float(first["success_threshold"])
        plt.axhline(thr, color="black", linestyle="--", linewidth=1, label="success_threshold")
        plt.legend()
    elif "tL" in first and "tH" in first:
        tL = float(first["tL"])
        tH = float(first["tH"])
        plt.axhline(tL, color="black", linestyle=":", linewidth=1, label="tL")
        plt.axhline(tH, color="black", linestyle="--", linewidth=1, label="tH")
        plt.legend()

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_doraemon_diagnostics(
    doraemon_log: List[Dict[str, Any]],
    title: str,
    save_path: str,
    show: bool = False,
) -> None:
    if not doraemon_log:
        return

    # Extract fields
    episodes = [x["episode"] for x in doraemon_log]
    g_est = [x["g_new"] for x in doraemon_log]
    entropy = [x["entropy_new"] for x in doraemon_log]
    alpha = [x["alpha"] for x in doraemon_log]
    raw_update_types = [x.get("update_type", None) for x in doraemon_log]

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    # Plot 1: Estimated Success Probability vs Alpha
    axes[0].plot(episodes, g_est, label="Estimated Success G(phi)", color="blue")
    axes[0].plot(episodes, alpha, label="Constraint Alpha", color="red", linestyle="--")
    axes[0].set_ylabel("Success Probability")
    axes[0].set_title(f"{title} - Success Constraint")
    axes[0].grid(True)
    axes[0].legend()

    # Plot 2: Entropy
    axes[1].plot(episodes, entropy, label="Entropy H(phi)", color="green")
    axes[1].set_ylabel("Entropy (nats)")
    axes[1].set_title("Distribution Entropy")
    axes[1].grid(True)

    # Plot 3: Update Type indicators
    # We map types to integers for a scatter plot or step plot
    type_map = {
        "entropy_max": 2,
        "entropy_max_from_backup": 1,
        "backup": 0,
        "backup_only": -1,
        "no_update": -2,
        "unknown": -3,
    }

    update_types = [normalize_update_type(t) for t in raw_update_types]
    y_types = [type_map.get(t, type_map["unknown"]) for t in update_types]

    axes[2].scatter(episodes, y_types, c="purple", marker="x")
    axes[2].set_yticks([-3, -2, -1, 0, 1, 2])
    axes[2].set_yticklabels(
        [
            "Unknown (log mismatch)",
            "No update",
            "Backup-only / recovery",
            "Backup-assisted update",
            "Entropy-max from backup",
            "Entropy-max update (main step)",
        ]
    )
    axes[2].set_ylabel("Update Mode")
    axes[2].set_xlabel("Episode")
    axes[2].grid(True)

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def train(
    env_id: str,
    log_dir: str,
    total_timesteps: int,
    model_cfg: ModelConfig,
    dr_method: str = "none",
    dr_config: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,

    range_log_csv: Optional[str] = None,
    range_log_freq_steps: int = 10_000,
    doraemon_log_csv: Optional[str] = None,
):
    set_global_seeds(model_cfg.seed)

    env = make_env(
        env_id=env_id,
        log_dir=log_dir,
        seed=model_cfg.seed,
        dr_method=dr_method,
        dr_config=dr_config,
        render_mode=None,
    )

    try:
        model = create_model(model_cfg, env)

        # Quick sanity log: confirm policy architecture (useful for Humanoid).
        try:
            pk = getattr(model, "policy_kwargs", None)
            mlp = getattr(getattr(model, "policy", None), "mlp_extractor", None)
            pi0 = getattr(getattr(mlp, "policy_net", None), "__getitem__", lambda _i: None)(0) if mlp else None
            vf0 = getattr(getattr(mlp, "value_net", None), "__getitem__", lambda _i: None)(0) if mlp else None
            pi_out = getattr(pi0, "out_features", None)
            vf_out = getattr(vf0, "out_features", None)
            print(f"[train] policy_kwargs={pk} | pi_out={pi_out} vf_out={vf_out}")
        except Exception:
            pass

        cb_list = []

        if range_log_csv is not None:
            cb_list.append(
                RangeLogCallback(
                    out_csv_path=range_log_csv,
                    log_freq_steps=range_log_freq_steps,
                    verbose=0,
                )
            )

        if doraemon_log_csv is not None and dr_method == "doraemon":
            cb_list.append(
                DoraemonLogCallback(
                    out_csv_path=doraemon_log_csv,
                    log_freq_steps=range_log_freq_steps, # reuse same freq
                    verbose=0,
                )
            )

        t0 = time.time()

        model.learn(
            total_timesteps=int(total_timesteps),
            callback=cb_list if cb_list else None,
        )
        t1 = time.time()
        print(f"[train] Done: {env_id} | steps={total_timesteps} | wall_time={t1-t0:.1f}s")

        # Print final DR ranges
        try:
            unwrapped = env.unwrapped
            if hasattr(unwrapped, "get_dr_ranges") and callable(getattr(unwrapped, "get_dr_ranges")):
                final_ranges = unwrapped.get_dr_ranges()
                print(f"\n[train] Final DR ranges ({dr_method}):")
                for group, d in final_ranges.items():
                    print(f"  {group}:")
                    for k, v in d.items():
                        print(f"    {k}: {v}")
        except Exception as e:
            print(f"[train] Could not fetch final DR ranges: {e}")

        # ADR plots
        if dr_method in {"adr_simple", "adr_paper"}:
            try:
                unwrapped = env.unwrapped
                if hasattr(unwrapped, "get_adr_log") and callable(getattr(unwrapped, "get_adr_log")):
                    adr_log = unwrapped.get_adr_log()
                    plot_adr_success_history(
                        adr_log=adr_log,
                        title=f"ADR success history ({dr_method})",
                        save_path=os.path.join(log_dir, f"{dr_method}_success_history.png"),
                        show=False,
                    )
            except Exception as e:
                print(f"[plot] Could not plot ADR success history: {e}")

        # DORAEMON plots
        if dr_method == "doraemon":
            try:
                unwrapped = env.unwrapped
                if hasattr(unwrapped, "get_doraemon_log") and callable(getattr(unwrapped, "get_doraemon_log")):
                    doraemon_log = unwrapped.get_doraemon_log()
                    plot_doraemon_diagnostics(
                        doraemon_log=doraemon_log,
                        title=f"DORAEMON diagnostics",
                        save_path=os.path.join(log_dir, "doraemon_diagnostics.png"),
                        show=False,
                    )
            except Exception as e:
                print(f"[plot] Could not plot DORAEMON diagnostics: {e}")

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
            model.save(save_path)
            print(f"[train] Saved: {save_path}")

        return model
    finally:
        # Always close, even on KeyboardInterrupt.
        try:
            env.close()
        except Exception:
            pass
