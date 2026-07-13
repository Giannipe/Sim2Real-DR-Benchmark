"""
Custom Hopper with Domain Randomization methods:
- none
- udr       (uniform DR with fixed ranges)
- cdr       (curriculum DR: range width widens with training steps)
- adr_simple (simplified ADR: expand on success, shrink on failure; success uses survival+return)
- adr_paper  (paper-style ADR: boundary sampling + buffers + two thresholds tL/tH)
- doraemon   (DORAEMON: entropy maximization under success constraint + KL trust region)

We train DR ONLY on source.
We evaluate on target with NO DR and explicit target configs (T1..T5).

Randomized parameters (training only):
- body_mass for bodies: torso(1), thigh(2), leg(3), foot(4)
- geom_friction sliding component ([:,0]) for geoms: floor(0), foot_geom(4)
- dof_damping for dofs: thigh_joint(3), leg_joint(4), foot_joint(5)

"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import gymnasium as gym
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

from .target_setups import TARGET_SETUPS
from ..dr.doraemon import doraemon_update

DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 2,
    "distance": 3.0,
    "lookat": np.array((0.0, 0.0, 1.15)),
    "elevation": -20.0,
}

# Indices chosen for DR:
MASS_BODY_IDXS = (1, 2, 3, 4)     # torso, thigh, leg, foot
FRIC_GEOM_IDXS = (0, 4)           # floor, foot_geom (sliding component only)
DAMP_DOF_IDXS = (3, 4, 5)         # thigh_joint, leg_joint, foot_joint

# Types
ScalarRange = Tuple[float, float]
MassRanges = Dict[int, ScalarRange]
FrictionRanges = Dict[int, ScalarRange]
DampingRanges = Dict[int, ScalarRange]

# DR ranges contain 3 sub-dicts:
# ranges = {"mass": {idx:(lo,hi)}, "friction": {geom:(lo,hi)}, "damping": {dof:(lo,hi)}}
DRRanges = Dict[str, Dict[int, ScalarRange]]

class CustomHopper(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
            "rgbd_tuple",
        ],
        "render_fps": 125,
    }

    def __init__(
        self,
        xml_file: str = "hopper.xml",
        frame_skip: int = 4,
        default_camera_config: Dict[str, Union[float, int]] = DEFAULT_CAMERA_CONFIG,
        forward_reward_weight: float = 1.0,
        ctrl_cost_weight: float = 1e-3,
        healthy_reward: float = 1.0,
        terminate_when_unhealthy: bool = True,
        healthy_state_range: Tuple[float, float] = (-100.0, 100.0),
        healthy_z_range: Tuple[float, float] = (0.7, float("inf")),
        healthy_angle_range: Tuple[float, float] = (-0.2, 0.2),
        reset_noise_scale: float = 5e-3,
        exclude_current_positions_from_observation: bool = True,
        domain: Optional[str] = None,
        target_setup: Optional[str] = None,   # for target envs: "T1".."T5"
        **kwargs,
    ):
        # Gymnasium uses EzPickle for serialization of env configs.
        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            default_camera_config,
            forward_reward_weight,
            ctrl_cost_weight,
            healthy_reward,
            terminate_when_unhealthy,
            healthy_state_range,
            healthy_z_range,
            healthy_angle_range,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            domain,
            target_setup,
            **kwargs,
        )

        # Store reward/termination parameters (same semantics as Gymnasium Hopper).
        self._forward_reward_weight = forward_reward_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_state_range = healthy_state_range
        self._healthy_z_range = healthy_z_range
        self._healthy_angle_range = healthy_angle_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = (
            exclude_current_positions_from_observation
        )

        # Domain label used to create a controlled mismatch (source vs target).
        self.domain = domain
        self.target_setup = target_setup

        # If the default XML name is used, resolve it relative to this file.
        if xml_file == "hopper.xml":
            xml_file = os.path.join(os.path.dirname(__file__), "assets/hopper.xml")

        # Initialize MuJoCo simulator from XML.
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=None,
            default_camera_config=default_camera_config,
            **kwargs,
        )

        self.metadata = {
            "render_modes": [
                "human",
                "rgb_array",
                "depth_array",
                "rgbd_tuple",
            ],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

        # Observation = qpos + qvel, optionally skipping the absolute x position.
        obs_size = (
            self.data.qpos.size
            + self.data.qvel.size
            - exclude_current_positions_from_observation
        )
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float64
        )

        self.observation_structure = {
            "skipped_qpos": 1 * exclude_current_positions_from_observation,
            "qpos": self.data.qpos.size
            - 1 * exclude_current_positions_from_observation,
            "qvel": self.data.qvel.size,
        }

        # Base parameters (SOURCE baseline)
        self.base_masses = np.copy(self.model.body_mass)
        self.base_geom_friction = np.copy(self.model.geom_friction)
        self.base_dof_damping = np.copy(self.model.dof_damping)

        # Apply explicit target setup (NO DR on target).
        # This modifies the model parameters deterministically.
        if self.domain == "target":
            if self.target_setup is None:
                raise ValueError("Target env requires target_setup (T1..T5)")
            self.apply_target_setup(self.target_setup)

        # After applying target setup, we store the baseline for that env instance.
        # IMPORTANT: for source baseline it's the original base;
        # for target envs it's the shifted target baseline.
        self.env_base_masses = np.copy(self.model.body_mass)
        self.env_base_geom_friction = np.copy(self.model.geom_friction)
        self.env_base_dof_damping = np.copy(self.model.dof_damping)

        # Domain Randomization (DR) configuration.
        self.dr_method: str = "none"  # "none", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"
        self.dr_config: Dict[str, Any] = {}  # DR hyperparameters (ranges, schedules, thresholds, ...)
        self._steps_seen: int = 0  # updated at every env.step() (used by CDR schedule)
        self._episodes_seen: int = 0  # updated at on_episode_end() (used by ADR)

        # DORAEMON state
        self._doraemon_phi: Dict[Tuple[str, int], Tuple[float, float]] = {}
        self._doraemon_support: Dict[Tuple[str, int], Tuple[float, float]] = {}
        self._doraemon_data: List[Tuple[Dict[Tuple[str, int], float], int]] = []
        self._doraemon_log: List[Dict[str, Any]] = []
        self._last_dr_sample: Dict[Tuple[str, int], float] = {}

        # ADR-paper boundary state + buffers
        self._adr_boundary_active: bool = False
        self._adr_boundary_idx: Optional[int] = None   # ("mass"/"friction"/"damping", idx)
        self._adr_boundary_side: Optional[str] = None  # "low", "high"

        self._adr_buf_low: Dict[Tuple[str, int], List[float]] = {}
        self._adr_buf_high: Dict[Tuple[str, int], List[float]] = {}

        # ADR logging (for plotting success/failure over training episodes).
        # Each entry is a small dict so train_common.py can create a simple plot.
        self._adr_log: List[Dict[str, Any]] = []

        # Debug prints (once at init)
        self._print_env_summary()

    # Print helper
    def _print_env_summary(self) -> None:
        print("\n===ENV SUMMARY ===")
        print(f"domain={self.domain}, target_setup={self.target_setup}")
        print("Bodies (mass):")
        for i in range(self.model.nbody):
            name = self.model.body(i).name
            print(f"  body {i:2d}: {name:>10s} mass={self.model.body_mass[i]:.6f}")

        print("\nGeoms (friction slide component):")
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            fr = self.model.geom_friction[i]
            print(f"  geom {i:2d}: {name:>10s} friction=[{fr[0]:.6g}, {fr[1]:.6g}, {fr[2]:.6g}]")

        print("\nDOF damping:")
        for i in range(self.model.nv):
            jname = self.model.joint(i).name if i < self.model.njnt else f"dof{i}"
            print(f"  dof {i:2d}: damping={self.model.dof_damping[i]:.6f} joint={jname}")
        print("=======\n")

    # Target setups (NO DR)
    def apply_target_setup(self, setup_name: str) -> None:
        if setup_name not in TARGET_SETUPS:
            raise ValueError(f"Unknown target setup {setup_name}. Choose from {list(TARGET_SETUPS.keys())}")
        cfg = TARGET_SETUPS[setup_name]

        # masses: apply per-body multipliers
        for bidx, mult in cfg["mass_mult"].items():
            if bidx not in MASS_BODY_IDXS:
                continue
            self.model.body_mass[bidx] = self.base_masses[bidx] * float(mult)

        # friction (sliding only): apply per-geom multipliers to component 0
        for gidx, mult in cfg["friction_slide_mult"].items():
            if gidx not in FRIC_GEOM_IDXS:
                continue
            self.model.geom_friction[gidx, 0] = self.base_geom_friction[gidx, 0] * float(mult)

        # damping: apply per-dof multipliers (only nonzero dofs)
        for didx, mult in cfg["damping_mult"].items():
            if didx not in DAMP_DOF_IDXS:
                continue
            base_val = self.base_dof_damping[didx]
            if base_val <= 0:
                continue
            self.model.dof_damping[didx] = base_val * float(mult)

    # Domain Randomization (DR) methods
    def set_dr(self, method: str, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Configure DR. Training script calls this before training.

        method:
          - "none": no mass randomization
          - "udr": fixed uniform randomization ranges
          - "cdr": uniform ranges with a schedule (widen over time)
          - "adr_simple": ranges adapted based on success signal (updated via on_episode_end)
          - "adr_paper": paper-style ADR
        """
        if config is None:
            config = {}

        # No DR allowed on target envs.
        if self.domain == "target" and method != "none":
            raise ValueError("DR must not be enabled on target envs. Evaluate target with dr_method='none'.")

        # Guard-rail: allow only known methods.
        if method not in {"none", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"}:
            raise ValueError(f"Unknown DR method: {method}")

        # Save the selected method and a private copy of the config.
        # (We copy because dictionaries are mutable in Python.)
        self.dr_method = method
        self.dr_config = deepcopy(config)

        # Reset ADR logs whenever a new DR method/config is set.
        self._adr_log = []

        # Reset DORAEMON logs/state
        self._doraemon_phi = {}
        self._doraemon_support = {}
        self._doraemon_data = []
        self._doraemon_log = []
        self._last_dr_sample = {}

        # Reset any episode-local boundary state (used only by ADR-paper).
        self._adr_boundary_active = False
        self._adr_boundary_idx = None
        self._adr_boundary_side = None
        self._adr_buf_low = {}
        self._adr_buf_high = {}

        # validation helpers
        def _val_range(lo: float, hi: float, name: str) -> Tuple[float, float]:
            lo = float(lo); hi = float(hi)
            if lo <= 0 or hi <= 0 or lo >= hi:
                raise ValueError(f"{name}: invalid range ({lo},{hi})")
            return lo, hi


        def validate_ranges(r: Any, name: str) -> DRRanges:
            if not isinstance(r, dict):
                raise ValueError(f"{name}: ranges must be dict")
            out: DRRanges = {"mass": {}, "friction": {}, "damping": {}}

            mass = r.get("mass", {})
            fric = r.get("friction", {})
            damp = r.get("damping", {})

            if not isinstance(mass, dict) or not isinstance(fric, dict) or not isinstance(damp, dict):
                raise ValueError(f"{name}: ranges must contain dicts for mass/friction/damping")

            for idx, (lo, hi) in mass.items():
                if int(idx) not in MASS_BODY_IDXS:
                    raise ValueError(f"{name}: mass idx={idx} not allowed (only {MASS_BODY_IDXS})")
                out["mass"][int(idx)] = _val_range(lo, hi, f"{name}.mass[{idx}]")

            for idx, (lo, hi) in fric.items():
                if int(idx) not in FRIC_GEOM_IDXS:
                    raise ValueError(f"{name}: friction geom idx={idx} not allowed (only {FRIC_GEOM_IDXS})")
                # avoid negative friction
                out["friction"][int(idx)] = _val_range(lo, hi, f"{name}.friction[{idx}]")

            for idx, (lo, hi) in damp.items():
                if int(idx) not in DAMP_DOF_IDXS:
                    raise ValueError(f"{name}: damping dof idx={idx} not allowed (only {DAMP_DOF_IDXS})")
                if self.env_base_dof_damping[int(idx)] <= 0:
                    raise ValueError(f"{name}: damping dof {idx} has base <= 0, cannot use multipliers")
                out["damping"][int(idx)] = _val_range(lo, hi, f"{name}.damping[{idx}]")

            # require at least one randomized parameter if method != none
            if method != "none":
                if len(out["mass"]) + len(out["friction"]) + len(out["damping"]) == 0:
                    raise ValueError(f"{name}: empty ranges (nothing to randomize)")

            return out

        def validate_support(r: Any, name: str) -> DRRanges:
            # Same schema as ranges, but interpreted as fixed bounded support for Beta distributions.
            return validate_ranges(r, name)

        if method == "none":
            if config != {}:
                raise ValueError("DR method 'none' should use empty config {}")

        if method == "udr":
            # UDR uses fixed multiplier ranges for each body index.
            self.dr_config["ranges"] = validate_ranges(self.dr_config.get("ranges"), "UDR")

        if method == "cdr":
            # CDR widens a symmetric range [1-w, 1+w] over training steps.
            for k in ["w_min", "w_max", "total_steps"]:
                if k not in self.dr_config:
                    raise ValueError(f"CDR requires config['{k}']")
            w_min = float(self.dr_config["w_min"])
            w_max = float(self.dr_config["w_max"])
            total_steps = int(self.dr_config["total_steps"])
            if not (0 <= w_min <= w_max):
                raise ValueError("CDR requires 0 <= w_min <= w_max")
            if total_steps <= 0:
                raise ValueError("CDR requires total_steps > 0")
            if 1.0 - w_max <= 0:
                raise ValueError("CDR w_max too large (1-w_max must be > 0)")

            # "which params are randomized" in CDR:
            # pass booleans or explicit lists; we use explicit lists here
            self.dr_config.setdefault("mass_idxs", list(MASS_BODY_IDXS))
            self.dr_config.setdefault("friction_geom_idxs", list(FRIC_GEOM_IDXS))
            self.dr_config.setdefault("damping_dof_idxs", list(DAMP_DOF_IDXS))
            self.dr_config.setdefault("schedule", "linear")

        if method == "adr_simple":
            # ADR-simple adapts all ranges after each episode based on a success score.
            # ranges + expansion/shrink params + scoring params
            self.dr_config["ranges"] = validate_ranges(self.dr_config.get("ranges"), "ADR_SIMPLE")
            self.dr_config.setdefault("expand_step", 0.02)
            self.dr_config.setdefault("shrink_step", 0.02)
            self.dr_config.setdefault("clip_low", 0.30)
            self.dr_config.setdefault("clip_high", 1.80)
            self.dr_config.setdefault("min_width", 0.02)

            # scoring
            self.dr_config.setdefault("w_survival", 0.5)        # weight on survival
            self.dr_config.setdefault("ret_scale", 1000.0)      # tanh scaling for return
            self.dr_config.setdefault("success_threshold", 0.75)

        if method == "adr_paper":
            # ADR-paper uses boundary episodes + buffers + thresholds to adapt one boundary at a time.
            self.dr_config["ranges"] = validate_ranges(self.dr_config.get("ranges"), "ADR_PAPER")
            self.dr_config.setdefault("pb", 0.2)               # probability of boundary episode
            self.dr_config.setdefault("buffer_size", 10)
            self.dr_config.setdefault("tL", 0.55)              # low threshold on score (0..1)
            self.dr_config.setdefault("tH", 0.75)              # high threshold on score (0..1)
            self.dr_config.setdefault("delta", 0.02)
            self.dr_config.setdefault("clip_low", 0.30)
            self.dr_config.setdefault("clip_high", 1.80)
            self.dr_config.setdefault("min_width", 0.02)

            # scoring (same as adr_simple)
            self.dr_config.setdefault("w_survival", 0.5)
            self.dr_config.setdefault("ret_scale", 1000.0)

            # init buffers for each boundary key
            for key in self._all_adr_boundary_keys():
                self._adr_buf_low[key] = []
                self._adr_buf_high[key] = []

        if method == "doraemon":
            # DORAEMON: keep fixed bounded support, update a factorized Beta distribution.
            self.dr_config["support"] = validate_support(self.dr_config.get("support"), "DORAEMON")

            # Paper-like defaults (see Algorithm 1 + Sec. 4.1)
            self.dr_config.setdefault("alpha", 0.5)  # desired in-distribution success rate (G >= alpha)
            self.dr_config.setdefault("eps_kl", 0.01)  # trust region size ε
            self.dr_config.setdefault("K", 50)  # episodes per distribution update
            self.dr_config.setdefault("beta_init", 15.0)  # Beta(a=b=15) init

            # Paper success indicator σ(τ): y = 1{J(τ) >= J_LB}.
            self.dr_config.setdefault("J_LB", 1300.0)

            # Build flattened support/phi dicts keyed by (group, idx)
            support: DRRanges = self.dr_config["support"]
            self._doraemon_support = {}
            for group in ["mass", "friction", "damping"]:
                for idx, (lo, hi) in support.get(group, {}).items():
                    self._doraemon_support[(group, int(idx))] = (float(lo), float(hi))

            init_ab = float(self.dr_config.get("beta_init", 100.0))
            self._doraemon_phi = {k: (init_ab, init_ab) for k in self._doraemon_support.keys()}
            self._doraemon_data = []
            self._doraemon_log = []

    def get_dr_ranges(self) -> Dict[str, Dict[int, Tuple[float, float]]]:
        if self.dr_method == "udr":
            return deepcopy(self.dr_config.get("ranges", {}))
        if self.dr_method == "cdr":
            return self._cdr_compute_ranges()
        if self.dr_method in {"adr_simple", "adr_paper"}:
            return deepcopy(self.dr_config.get("ranges", {}))
        if self.dr_method == "doraemon":
            # For range logging compatibility, return the fixed bounded support.
            return deepcopy(self.dr_config.get("support", {}))
        return {"mass": {}, "friction": {}, "damping": {}}

    def get_adr_log(self) -> List[Dict[str, Any]]:
        return list(self._adr_log)

    def get_doraemon_log(self) -> List[Dict[str, Any]]:
        return list(self._doraemon_log)

    def on_episode_end(self, episode_return: float, episode_len: int, truncated: bool = False) -> None:
        """
        Called by training callback at episode end.
        truncated=True means TimeLimit reached (survived full horizon).
        """
        # This is called by the training callback (see DRCallback in train_common.py).
        # It is a hook for DR methods that need episode-level feedback (ADR).
        self._episodes_seen += 1

        # For ADR methods we store a compact "episode log" so we can plot success/failure.
        # We compute the score before applying the update.
        if self.dr_method in {"adr_simple", "adr_paper"}:
            score = self._adr_score(float(episode_return), int(episode_len), bool(truncated))
            entry: Dict[str, Any] = {
                "episode": int(self._episodes_seen),
                "method": str(self.dr_method),
                "score": float(score),
                "truncated": bool(truncated),
                # For ADR-paper we only update on boundary episodes; keep that info.
                "boundary": bool(self._adr_boundary_active),
                "boundary_key": self._adr_boundary_idx,
                "boundary_side": self._adr_boundary_side,
            }

            if self.dr_method == "adr_simple":
                thr = float(self.dr_config.get("success_threshold", 0.75))
                entry["success_threshold"] = thr
                entry["success"] = bool(score >= thr)
            else:
                # For ADR-paper, we mark success/failure using the paper thresholds.
                # (Only meaningful for boundary episodes.)
                tL = float(self.dr_config.get("tL", 0.55))
                tH = float(self.dr_config.get("tH", 0.75))
                entry["tL"] = tL
                entry["tH"] = tH
                if score >= tH:
                    entry["success"] = True
                elif score <= tL:
                    entry["success"] = False
                else:
                    entry["success"] = None  # neutral zone

            self._adr_log.append(entry)

        if self.dr_method == "adr_simple":
            # Update ranges immediately after every episode.
            self._adr_simple_update(episode_return=float(episode_return), episode_len=int(episode_len), truncated=bool(truncated))

        elif self.dr_method == "adr_paper":
            # Update only if the episode was a boundary episode.
            self._adr_paper_update(episode_return=float(episode_return), episode_len=int(episode_len), truncated=bool(truncated))

        elif self.dr_method == "doraemon":
            self._doraemon_on_episode_end(
                episode_return=float(episode_return),
                episode_len=int(episode_len),
                truncated=bool(truncated),
            )

    @property
    def healthy_reward(self) -> float:
        # Survival reward (1.0 if healthy, else 0.0) scaled by _healthy_reward.
        return self.is_healthy * self._healthy_reward

    def control_cost(self, action) -> float:
        # Standard quadratic control penalty.
        control_cost = self._ctrl_cost_weight * np.sum(np.square(action))
        return control_cost

    @property
    def is_healthy(self) -> bool:
        # The hopper is healthy if state variables stay inside given ranges.
        z, angle = self.data.qpos[1:3]
        state = self.state_vector()[2:]

        min_state, max_state = self._healthy_state_range
        min_z, max_z = self._healthy_z_range
        min_angle, max_angle = self._healthy_angle_range

        healthy_state = np.all(np.logical_and(min_state < state, state < max_state))
        healthy_z = min_z < z < max_z
        healthy_angle = min_angle < angle < max_angle

        is_healthy = all((healthy_state, healthy_z, healthy_angle))

        return is_healthy

    def _get_obs(self):
        # Observation: concatenation of joint positions and clipped joint velocities.
        position = self.data.qpos.flatten()
        velocity = np.clip(self.data.qvel.flatten(), -10, 10)

        if self._exclude_current_positions_from_observation:
            # Drop the absolute x position to make the task translation-invariant.
            position = position[1:]

        observation = np.concatenate((position, velocity)).ravel()
        return observation

    def step(self, action):
        # Gymnasium step() API: returns (obs, reward, terminated, truncated, info).
        # Progress DR schedule (CDR uses number of environment steps).
        self._steps_seen += 1

        # Compute x-velocity from position difference.
        x_position_before = self.data.qpos[0]
        self.do_simulation(action, self.frame_skip)
        x_position_after = self.data.qpos[0]
        x_velocity = (x_position_after - x_position_before) / self.dt

        observation = self._get_obs()
        # Compute reward and breakdown info.
        reward, reward_info = self._get_rew(x_velocity, action)
        # "terminated" is true when the hopper is unhealthy and termination is enabled.
        terminated = (not self.is_healthy) and self._terminate_when_unhealthy
        # Info dict is useful for debugging/plotting.
        info = {
            "x_position": x_position_after,
            "z_distance_from_origin": self.data.qpos[1] - self.init_qpos[1],
            "x_velocity": x_velocity,
            **reward_info,
            "is_success_state": bool(self.is_healthy),
        }

        if self.render_mode == "human":
            self.render()

        # We do not use time-limit truncation here (Gymnasium wrapper can still add it).
        return observation, float(reward), bool(terminated), False, info

    def _get_rew(self, x_velocity: float, action):
        # Forward reward encourages moving to the right.
        forward_reward = self._forward_reward_weight * x_velocity
        healthy_reward = self.healthy_reward
        rewards = forward_reward + healthy_reward

        # Control cost penalizes large actions.
        ctrl_cost = self.control_cost(action)
        costs = ctrl_cost

        reward = rewards - costs

        reward_info = {
            "reward_forward": forward_reward,
            "reward_ctrl": -ctrl_cost,
            "reward_survive": healthy_reward,
        }

        return reward, reward_info

    def reset_model(self):
        # Called by MujocoEnv.reset(); we implement per-episode randomization here.
        # Always restore env baseline parameters (source baseline or target baseline)
        self.model.body_mass[:] = self.env_base_masses
        self.model.geom_friction[:] = self.env_base_geom_friction
        self.model.dof_damping[:] = self.env_base_dof_damping

        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        # Randomize initial state slightly (standard in Gymnasium Mujoco envs).
        qpos = self.init_qpos + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
        )
        qvel = self.init_qvel + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nv
        )

        self.set_state(qpos, qvel)

        # Reset boundary state (ADR-paper uses boundary episodes).
        self._adr_boundary_active = False
        self._adr_boundary_idx = None
        self._adr_boundary_side = None

        # Apply DR once per episode (on reset).
        # This ensures the whole episode uses the same randomized masses.
        if self.domain == "source" and self.dr_method != "none":
            self._last_dr_sample = {}
            self._apply_domain_randomization()

        observation = self._get_obs()
        return observation


    # Domain Randomization core
    def _apply_domain_randomization(self) -> None:
        # Dispatch to the selected DR method.
        if self.dr_method == "udr":
            # Sample masses uniformly in fixed ranges.
            self._apply_ranges(self.dr_config["ranges"])

        elif self.dr_method == "cdr":
            # Compute current curriculum ranges and sample masses.
            ranges = self._cdr_compute_ranges()
            self._apply_ranges(ranges)

        elif self.dr_method == "adr_simple":
            # Use the current adaptive ranges (updated by _adr_simple_update).
            self._apply_ranges(self.dr_config["ranges"])

        elif self.dr_method == "adr_paper":
            # Sample either a boundary episode or a normal episode.
            self._adr_paper_sample_and_apply()

        elif self.dr_method == "doraemon":
            self._doraemon_sample_and_apply()

        else:
            raise RuntimeError(f"Invalid dr_method: {self.dr_method}")

    def _doraemon_success_indicator(self, episode_return: float, episode_len: int, truncated: bool) -> int:
        # Paper-style: y = 1{J(\tau) >= J_LB}.
        # (episode_len/truncated are unused for DORAEMON success in the paper formulation.)
        _ = episode_len
        _ = truncated
        thr = float(self.dr_config["J_LB"])
        return int(float(episode_return) >= thr)

    def _doraemon_sample_and_apply(self) -> None:
        # Sample multipliers from factorized Beta distributions on the fixed support.
        if not self._doraemon_phi or not self._doraemon_support:
            raise RuntimeError("DORAEMON not initialized: missing phi/support")

        masses = np.copy(self.env_base_masses)
        fric = np.copy(self.env_base_geom_friction)
        damp = np.copy(self.env_base_dof_damping)

        for (group, idx), (lo, hi) in self._doraemon_support.items():
            a, b = self._doraemon_phi[(group, idx)]
            z = float(self.np_random.beta(float(a), float(b)))
            mult = float(lo + (hi - lo) * z)
            self._last_dr_sample[(group, idx)] = mult

            if group == "mass" and idx in MASS_BODY_IDXS:
                masses[idx] = self.env_base_masses[idx] * mult
            elif group == "friction" and idx in FRIC_GEOM_IDXS:
                fric[idx, 0] = self.env_base_geom_friction[idx, 0] * mult
            elif group == "damping" and idx in DAMP_DOF_IDXS and self.env_base_dof_damping[idx] > 0:
                damp[idx] = self.env_base_dof_damping[idx] * mult

        self.model.body_mass[:] = masses
        self.model.geom_friction[:] = fric
        self.model.dof_damping[:] = damp

    def _doraemon_on_episode_end(self, episode_return: float, episode_len: int, truncated: bool) -> None:
        # Store data for IS estimate: (xi, sigma).
        if not self._last_dr_sample:
            return

        y = self._doraemon_success_indicator(episode_return, episode_len, truncated)
        self._doraemon_data.append((dict(self._last_dr_sample), int(y)))

        K = int(self.dr_config.get("K", 50))
        if K <= 0:
            return
        if len(self._doraemon_data) < K:
            return

        alpha = float(self.dr_config.get("alpha", 0.5))
        eps_kl = float(self.dr_config.get("eps_kl", 0.01))

        # Scipy-based solver (paper faithful).
        phi_new, diag = doraemon_update(
            phi=self._doraemon_phi,
            support=self._doraemon_support,
            data=list(self._doraemon_data),
            alpha=alpha,
            eps_kl=eps_kl,
        )

        # Simple metric to understand whether the optimizer actually changed the distribution.
        try:
            ab_old = np.asarray(list(self._doraemon_phi.values()), dtype=float)
            ab_new = np.asarray(list(phi_new.values()), dtype=float)
            phi_changed_linf = float(np.max(np.abs(ab_new - ab_old))) if ab_old.shape == ab_new.shape and ab_old.size else float("nan")
        except Exception:
            phi_changed_linf = float("nan")

        # Log one entry per distribution update
        # Also log summary statistics of the Beta parameters (for plotting alpha/beta evolution).
        try:
            ab = np.asarray(list(phi_new.values()), dtype=float)  # (D,2)
            a_mean = float(np.mean(ab[:, 0])) if ab.size else float("nan")
            b_mean = float(np.mean(ab[:, 1])) if ab.size else float("nan")
            beta_mean = float(0.5 * (a_mean + b_mean)) if np.isfinite(a_mean) and np.isfinite(b_mean) else float("nan")
        except Exception:
            a_mean = float("nan")
            b_mean = float("nan")
            beta_mean = float("nan")

        self._doraemon_log.append(
            {
                "episode": int(self._episodes_seen),
                "update": int(len(self._doraemon_log) + 1),
                "update_type": str(diag.update_type),
                "success": bool(diag.success),
                "message": str(diag.message),
                "g_old": float(diag.g_old),
                "g_new": float(diag.g_new),
                "alpha": float(alpha),
                "a_mean": float(a_mean),
                "b_mean": float(b_mean),
                "beta_mean": float(beta_mean),
                "beta_init": float(self.dr_config.get("beta_init", float("nan"))),
                "entropy_old": float(diag.entropy_old),
                "entropy_new": float(diag.entropy_new),
                "kl_new_old": float(diag.kl_new_old),
                "phi_changed_linf": float(phi_changed_linf),
                "J_LB": float(self.dr_config["J_LB"]),
            }
        )

        self._doraemon_phi = dict(phi_new)
        self._doraemon_data = []


    def _apply_ranges(self, ranges: DRRanges) -> None:
        # Start from baseline (source baseline) and sample multipliers
        masses = np.copy(self.env_base_masses)
        fric = np.copy(self.env_base_geom_friction)
        damp = np.copy(self.env_base_dof_damping)

        # Mass multipliers
        for bidx, (lo, hi) in ranges.get("mass", {}).items():
            if bidx in MASS_BODY_IDXS:
                masses[bidx] = self.env_base_masses[bidx] * self.np_random.uniform(lo, hi)

        # Friction sliding multipliers (component 0 only)
        for gidx, (lo, hi) in ranges.get("friction", {}).items():
            if gidx in FRIC_GEOM_IDXS:
                fric[gidx, 0] = self.env_base_geom_friction[gidx, 0] * self.np_random.uniform(lo, hi)

        # Damping multipliers
        for didx, (lo, hi) in ranges.get("damping", {}).items():
            if didx in DAMP_DOF_IDXS and self.env_base_dof_damping[didx] > 0:
                damp[didx] = self.env_base_dof_damping[didx] * self.np_random.uniform(lo, hi)

        self.model.body_mass[:] = masses
        self.model.geom_friction[:] = fric
        self.model.dof_damping[:] = damp


    def _cdr_compute_ranges(self) -> DRRanges:
        cfg = self.dr_config
        w_min = float(cfg["w_min"])
        w_max = float(cfg["w_max"])
        total_steps = int(cfg["total_steps"])
        schedule = cfg.get("schedule", "linear")

        progress = min(1.0, self._steps_seen / max(1, total_steps))
        if schedule == "linear":
            w = w_min + (w_max - w_min) * progress
        else:
            raise ValueError(f"Unsupported CDR schedule: {schedule}")

        lo = 1.0 - w
        hi = 1.0 + w

        mass_idxs = [int(i) for i in cfg.get("mass_idxs", list(MASS_BODY_IDXS))]
        fric_idxs = [int(i) for i in cfg.get("friction_geom_idxs", list(FRIC_GEOM_IDXS))]
        damp_idxs = [int(i) for i in cfg.get("damping_dof_idxs", list(DAMP_DOF_IDXS))]

        out: DRRanges = {"mass": {}, "friction": {}, "damping": {}}
        for i in mass_idxs:
            if i in MASS_BODY_IDXS:
                out["mass"][i] = (lo, hi)
        for i in fric_idxs:
            if i in FRIC_GEOM_IDXS:
                out["friction"][i] = (lo, hi)
        for i in damp_idxs:
            if i in DAMP_DOF_IDXS and self.env_base_dof_damping[i] > 0:
                out["damping"][i] = (lo, hi)
        return out


    # ADR scoring function
    # "How good was the episode?" used by both ADR variants
    def _adr_score(self, episode_return: float, episode_len: int, truncated: bool) -> float:
        """
        score in [0,1] range:
        - survival: continuous proxy in [0,1] based on episode length
        - return: tanh(return / ret_scale) in (0,1)
        """
        cfg = self.dr_config
        w_surv = float(cfg.get("w_survival", 0.5))
        ret_scale = float(cfg.get("ret_scale", 1000.0))

        # Episode horizon used to normalize episode_len into [0,1].
        # NOTE: In this project the envs are registered with max_episode_steps=500.
        horizon = float(cfg.get("horizon", 500.0))

        # Survival proxy: use a continuous signal so ADR can succeed even when
        # episodes rarely reach the time-limit (truncated=True).
        # If truncated, we still clamp to 1.0.
        if horizon <= 0:
            horizon = 500.0
        surv = min(1.0, float(episode_len) / horizon)
        if truncated:
            surv = 1.0
        # Return proxy: squashed into (0,1) using tanh.
        ret_score = float(np.tanh(episode_return / max(1e-6, ret_scale)))

        score = w_surv * surv + (1.0 - w_surv) * ret_score
        return float(np.clip(score, 0.0, 1.0))


    # ADR simplified update
    def _adr_simple_update(self, episode_return: float, episode_len: int, truncated: bool) -> None:
        cfg = self.dr_config
        ranges: DRRanges = cfg["ranges"]

        score = self._adr_score(episode_return, episode_len, truncated)
        thr = float(cfg.get("success_threshold", 0.75))

        expand_step = float(cfg.get("expand_step", 0.02))
        shrink_step = float(cfg.get("shrink_step", 0.02))
        clip_low = float(cfg.get("clip_low", 0.30))
        clip_high = float(cfg.get("clip_high", 1.80))
        min_width = float(cfg.get("min_width", 0.02))

        success = (score >= thr)

        def upd_interval(lo: float, hi: float) -> Tuple[float, float]:
            if success:
                lo2 = max(clip_low, lo - expand_step)
                hi2 = min(clip_high, hi + expand_step)
            else:
                lo2 = min(lo + shrink_step, 1.0)
                hi2 = max(hi - shrink_step, 1.0)

            if hi2 - lo2 < min_width:
                mid = 0.5 * (lo2 + hi2)
                lo2 = max(clip_low, mid - 0.5 * min_width)
                hi2 = min(clip_high, mid + 0.5 * min_width)
                if hi2 <= lo2:
                    hi2 = min(clip_high, lo2 + min_width)
            return float(lo2), float(hi2)

        new_ranges: DRRanges = {"mass": {}, "friction": {}, "damping": {}}
        for group in ["mass", "friction", "damping"]:
            for idx, (lo, hi) in ranges.get(group, {}).items():
                new_ranges[group][int(idx)] = upd_interval(float(lo), float(hi))

        cfg["ranges"] = new_ranges


    # ADR paper-style sampling and application
    def _all_adr_boundary_keys(self) -> List[Tuple[str, int]]:
        keys: List[Tuple[str, int]] = []
        for i in MASS_BODY_IDXS:
            keys.append(("mass", int(i)))
        for i in FRIC_GEOM_IDXS:
            keys.append(("friction", int(i)))
        for i in DAMP_DOF_IDXS:
            if self.env_base_dof_damping[int(i)] > 0:
                keys.append(("damping", int(i)))
        return keys

    def _adr_paper_sample_and_apply(self) -> None:
        """
        With probability pb:
        - pick one idx and side (low/high)
        - force that parameter at boundary
        - sample others uniformly inside ranges

        Otherwise:
        - sample all uniformly (training episode)
        """
        cfg = self.dr_config
        pb = float(cfg.get("pb", 0.2))
        ranges: DRRanges = cfg["ranges"]

        do_boundary = (self.np_random.uniform() < pb)

        masses = np.copy(self.env_base_masses)
        fric = np.copy(self.env_base_geom_friction)
        damp = np.copy(self.env_base_dof_damping)

        if do_boundary:
            keys = self._all_adr_boundary_keys()
            key = keys[int(self.np_random.integers(0, len(keys)))]
            side = "low" if (self.np_random.uniform() < 0.5) else "high"

            self._adr_boundary_active = True
            self._adr_boundary_idx = key
            self._adr_boundary_side = side

            # sample everything; clamp only chosen boundary
            for group in ["mass", "friction", "damping"]:
                for idx, (lo, hi) in ranges.get(group, {}).items():
                    idx = int(idx)
                    if (group, idx) == key:
                        mult = lo if side == "low" else hi
                    else:
                        mult = self.np_random.uniform(lo, hi)

                    if group == "mass" and idx in MASS_BODY_IDXS:
                        masses[idx] = self.env_base_masses[idx] * mult
                    elif group == "friction" and idx in FRIC_GEOM_IDXS:
                        fric[idx, 0] = self.env_base_geom_friction[idx, 0] * mult
                    elif group == "damping" and idx in DAMP_DOF_IDXS and self.env_base_dof_damping[idx] > 0:
                        damp[idx] = self.env_base_dof_damping[idx] * mult
        else:
            self._adr_boundary_active = False
            self._adr_boundary_idx = None
            self._adr_boundary_side = None

            for group in ["mass", "friction", "damping"]:
                for idx, (lo, hi) in ranges.get(group, {}).items():
                    idx = int(idx)
                    mult = self.np_random.uniform(lo, hi)
                    if group == "mass" and idx in MASS_BODY_IDXS:
                        masses[idx] = self.env_base_masses[idx] * mult
                    elif group == "friction" and idx in FRIC_GEOM_IDXS:
                        fric[idx, 0] = self.env_base_geom_friction[idx, 0] * mult
                    elif group == "damping" and idx in DAMP_DOF_IDXS and self.env_base_dof_damping[idx] > 0:
                        damp[idx] = self.env_base_dof_damping[idx] * mult

        self.model.body_mass[:] = masses
        self.model.geom_friction[:] = fric
        self.model.dof_damping[:] = damp

    # ADR paper-style update
    def _adr_paper_update(self, episode_return: float, episode_len: int, truncated: bool) -> None:
        if not self._adr_boundary_active:
            return
        if self._adr_boundary_idx is None or self._adr_boundary_side is None:
            return

        cfg = self.dr_config
        ranges: DRRanges = cfg["ranges"]

        score = self._adr_score(episode_return, episode_len, truncated)

        buffer_size = int(cfg.get("buffer_size", 10))
        tL = float(cfg.get("tL", 0.55))
        tH = float(cfg.get("tH", 0.75))
        delta = float(cfg.get("delta", 0.02))
        clip_low = float(cfg.get("clip_low", 0.30))
        clip_high = float(cfg.get("clip_high", 1.80))
        min_width = float(cfg.get("min_width", 0.02))

        key = self._adr_boundary_idx
        side = self._adr_boundary_side

        # push into buffer
        if side == "low":
            buf = self._adr_buf_low[key]
            buf.append(score)
            if len(buf) < buffer_size:
                return
            avg = float(np.mean(buf))
            self._adr_buf_low[key] = []
        else:
            buf = self._adr_buf_high[key]
            buf.append(score)
            if len(buf) < buffer_size:
                return
            avg = float(np.mean(buf))
            self._adr_buf_high[key] = []

        group, idx = key
        idx = int(idx)

        if group not in ranges or idx not in ranges[group]:
            return

        lo, hi = ranges[group][idx]

        # update rule
        if avg >= tH:
            if side == "low":
                lo2 = max(clip_low, lo - delta)
                hi2 = hi
            else:
                lo2 = lo
                hi2 = min(clip_high, hi + delta)
        elif avg <= tL:
            if side == "low":
                lo2 = min(lo + delta, hi - min_width)
                hi2 = hi
            else:
                lo2 = lo
                hi2 = max(hi - delta, lo + min_width)
        else:
            return

        if hi2 - lo2 < min_width:
            mid = 0.5 * (lo2 + hi2)
            lo2 = max(clip_low, mid - 0.5 * min_width)
            hi2 = min(clip_high, mid + 0.5 * min_width)
            if hi2 <= lo2:
                hi2 = min(clip_high, lo2 + min_width)

        # update only that boundary
        new_ranges = deepcopy(ranges)
        new_ranges[group][idx] = (float(lo2), float(hi2))
        cfg["ranges"] = new_ranges

    # Debugging / parameter access
    def get_parameters_snapshot(self) -> Dict[str, Any]:
        return {
            "masses": np.array(self.model.body_mass, dtype=float).tolist(),
            "friction_slide": np.array(self.model.geom_friction[:, 0], dtype=float).tolist(),
            "damping": np.array(self.model.dof_damping, dtype=float).tolist(),
        }


"""
    Registered environments
"""
gym.register(
    id="CustomHopper-source-v0",
    entry_point="%s:CustomHopper" % __name__,
    max_episode_steps=500,
    kwargs={"domain": "source"},
)

# target setup envs
for _setup in TARGET_SETUPS.keys():
    gym.register(
        id=f"CustomHopper-target-{_setup}-v0",
        entry_point="%s:CustomHopper" % __name__,
        max_episode_steps=500,
        kwargs={"domain": "target", "target_setup": _setup},
    )
