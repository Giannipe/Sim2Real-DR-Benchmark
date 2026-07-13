"""
tune_hopper_grid.py

Tuning grid (10+ configs) for CustomHopper using SB3 PPO or SAC.
Metrics (per config):
- s2s: mean_reward ± std_reward, mean_episode_length
- s2t: mean_reward ± std_reward, mean_episode_length
- t2t: mean_reward ± std_reward, mean_episode_length

Outputs:
- CSV table
- Excel table
"""

import os
import sys
import time
import datetime
import secrets
import itertools
from typing import Dict, Any, List, Tuple

from pathlib import Path

import numpy as np
import pandas as pd
import gymnasium as gym

# Allow running this file directly by ensuring the package root ./src is on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = str(PROJECT_ROOT / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from sim2real_dr.env.custom_hopper import *  # registers envs

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy


# =========================
# EDIT HERE
# =========================
ALGO = "sac"  # "ppo" or "sac"
N_CONFIGS = 10

SOURCE_ENV_ID = "CustomHopper-source-v0"
TARGET_ENV_ID = "CustomHopper-target-v0"

SEED = 42
EVAL_EPISODES = 50

LOG_ROOT = "./runs/tmp/hopper_tuning_grid/"
_RUN_ID = os.environ.get("RL_RUN_ID")
if not _RUN_ID:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _RUN_ID = f"tune_{ts}_{os.getpid()}_{secrets.token_hex(2)}"

LOG_ROOT = os.path.join(LOG_ROOT, _RUN_ID)
OUT_CSV = os.path.join(LOG_ROOT, "hopper_tuning_grid_results.csv")


# =========================
# Parameter grids
# =========================
PPO_GRID = {
    "lr":        [1e-4, 3e-4, 5e-4],
    "timesteps": [100_000, 200_000, 300_000],
    "n_steps":   [512, 1024, 2048],
    # choose values that work well with n_steps (and usually divide it)
    "batch_size":[64, 128, 256],
    "clip_range":[0.1, 0.2, 0.3],
}

SAC_GRID = {
    "lr":         [1e-4, 3e-4, 5e-4],
    "timesteps":  [100_000, 200_000, 300_000],
    "buffer_size":[200_000, 500_000, 1_000_000],
    "batch_size": [128, 256],
    "tau":        [0.005, 0.01, 0.02],
}


# =========================
# Utils
# =========================
def set_seed(seed: int):
    if seed is not None and seed >= 0:
        np.random.seed(seed)

def make_env(env_id: str, log_dir: str, seed: int) -> gym.Env:
    env = gym.make(env_id)
    os.makedirs(log_dir, exist_ok=True)
    env = Monitor(env, log_dir)

    if seed is not None and seed >= 0:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env

def eval_metrics(model, env_id: str, seed: int, n_episodes: int) -> Tuple[float, float, float]:
    """
    Returns: mean_reward, std_reward, mean_episode_length
    """
    env = gym.make(env_id)
    if seed is not None and seed >= 0:
        env.reset(seed=seed)
        env.action_space.seed(seed)

    ep_rewards, ep_lengths = evaluate_policy(
        model,
        env,
        n_eval_episodes=n_episodes,
        deterministic=True,
        return_episode_rewards=True,
    )
    env.close()

    ep_rewards = np.array(ep_rewards, dtype=np.float64)
    ep_lengths = np.array(ep_lengths, dtype=np.float64)

    return float(ep_rewards.mean()), float(ep_rewards.std(ddof=0)), float(ep_lengths.mean())

def all_combinations(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    combos = []
    for prod in itertools.product(*values):
        combos.append({k: v for k, v in zip(keys, prod)})
    return combos

def pick_n_configs(configs: List[Dict[str, Any]], n: int, seed: int) -> List[Dict[str, Any]]:
    if len(configs) < n:
        raise ValueError(f"Not enough combinations: {len(configs)} < {n}")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(configs))
    rng.shuffle(idx)
    picked = [configs[i] for i in idx[:n]]
    return picked

def run_one_config(algo: str, cfg: Dict[str, Any], cfg_id: int) -> Dict[str, Any]:
    """
    Train:
      - model_source on SOURCE_ENV_ID
      - model_target on TARGET_ENV_ID
    Evaluate:
      - s2s, s2t, t2t
    """
    run_name = f"{algo}_cfg{cfg_id:03d}"
    run_dir = os.path.join(LOG_ROOT, run_name)
    os.makedirs(run_dir, exist_ok=True)

    row: Dict[str, Any] = {"algo": algo, "cfg_id": cfg_id, **cfg}

    # ---- Train source model ----
    t0 = time.time()
    env_s = make_env(SOURCE_ENV_ID, log_dir=os.path.join(run_dir, "train_source"), seed=SEED)

    if algo == "ppo":
        model_s = PPO(
            "MlpPolicy",
            env_s,
            learning_rate=cfg["lr"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            clip_range=cfg["clip_range"],
            seed=SEED,
            verbose=0,
        )
    else:
        model_s = SAC(
            "MlpPolicy",
            env_s,
            learning_rate=cfg["lr"],
            buffer_size=cfg["buffer_size"],
            batch_size=cfg["batch_size"],
            tau=cfg["tau"],
            seed=SEED,
            verbose=0,
        )

    model_s.learn(total_timesteps=int(cfg["timesteps"]))
    env_s.close()
    row["train_time_source_sec"] = float(time.time() - t0)

    # ---- Train target model ----
    t1 = time.time()
    env_t = make_env(TARGET_ENV_ID, log_dir=os.path.join(run_dir, "train_target"), seed=SEED)

    if algo == "ppo":
        model_t = PPO(
            "MlpPolicy",
            env_t,
            learning_rate=cfg["lr"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            clip_range=cfg["clip_range"],
            seed=SEED,
            verbose=0,
        )
    else:
        model_t = SAC(
            "MlpPolicy",
            env_t,
            learning_rate=cfg["lr"],
            buffer_size=cfg["buffer_size"],
            batch_size=cfg["batch_size"],
            tau=cfg["tau"],
            seed=SEED,
            verbose=0,
        )

    model_t.learn(total_timesteps=int(cfg["timesteps"]))
    env_t.close()
    row["train_time_target_sec"] = float(time.time() - t1)

    # ---- Evaluate ----
    s2s = eval_metrics(model_s, SOURCE_ENV_ID, seed=SEED, n_episodes=EVAL_EPISODES)
    s2t = eval_metrics(model_s, TARGET_ENV_ID, seed=SEED, n_episodes=EVAL_EPISODES)
    t2t = eval_metrics(model_t, TARGET_ENV_ID, seed=SEED, n_episodes=EVAL_EPISODES)

    row.update({
        "s2s_mean_reward": s2s[0], "s2s_std_reward": s2s[1], "s2s_mean_ep_len": s2s[2],
        "s2t_mean_reward": s2t[0], "s2t_std_reward": s2t[1], "s2t_mean_ep_len": s2t[2],
        "t2t_mean_reward": t2t[0], "t2t_std_reward": t2t[1], "t2t_mean_ep_len": t2t[2],
    })

    # cleanup
    del model_s
    del model_t

    return row


def main():
    set_seed(SEED)
    os.makedirs(LOG_ROOT, exist_ok=True)

    if ALGO not in ("ppo", "sac"):
        raise ValueError("ALGO must be 'ppo' or 'sac'")

    grid = PPO_GRID if ALGO == "ppo" else SAC_GRID
    combos = all_combinations(grid)
    configs = pick_n_configs(combos, N_CONFIGS, seed=SEED)

    print(f"\n=== RUNNING {ALGO.upper()} GRID: {N_CONFIGS} configs (sampled from {len(combos)} combos) ===\n")

    rows = []
    for i, cfg in enumerate(configs, start=1):
        print(f"[{i}/{N_CONFIGS}] cfg = {cfg}")
        row = run_one_config(ALGO, cfg, cfg_id=i)
        rows.append(row)

        print(
            f"  s2s: {row['s2s_mean_reward']:.2f} ± {row['s2s_std_reward']:.2f} | "
            f"avg_len {row['s2s_mean_ep_len']:.1f}"
        )
        print(
            f"  s2t: {row['s2t_mean_reward']:.2f} ± {row['s2t_std_reward']:.2f} | "
            f"avg_len {row['s2t_mean_ep_len']:.1f}"
        )
        print(
            f"  t2t: {row['t2t_mean_reward']:.2f} ± {row['t2t_std_reward']:.2f} | "
            f"avg_len {row['t2t_mean_ep_len']:.1f}"
        )
        print("")

    df = pd.DataFrame(rows)

    # Save table outputs
    df.to_csv(OUT_CSV, index=False)

    print(f"Saved CSV  -> {OUT_CSV}")
    print("\nDone.")


if __name__ == "__main__":
    main()
