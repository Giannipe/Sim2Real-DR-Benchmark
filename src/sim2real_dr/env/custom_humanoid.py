"""
Custom Humanoid (based on Gymnasium Humanoid-v5) with Domain Randomization methods:
- none
- udr        (uniform DR with fixed ranges)
- cdr        (curriculum DR: range width widens with training steps)
- adr_simple (simplified ADR: expand on success, shrink on failure; success uses survival+return)
- adr_paper  (paper-style ADR: boundary sampling + buffers + two thresholds tL/tH)
- doraemon   (DORAEMON: entropy maximization under success constraint + KL trust region)

We train DR ONLY on source.
We evaluate on target with NO DR and explicit target configs (T1..T5).

Randomized parameters (training only; chosen subset "legs + floor"):
- body_mass for bodies: right_thigh, right_shin, right_foot, left_thigh, left_shin, left_foot
- geom_friction sliding component ([:,0]) for geoms: floor, right_foot, left_foot
- dof_damping for dofs (hips + knees):
    right_hip_x/y/z, right_knee, left_hip_x/y/z, left_knee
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

# Gymnasium renamed modules across versions; keep a robust import.
try:
    from gymnasium.envs.mujoco.humanoid_v5 import HumanoidEnv as GymHumanoidEnv
except Exception:
    from gymnasium.envs.mujoco.humanoid_v4 import HumanoidEnv as GymHumanoidEnv

from .target_setups import TARGET_SETUPS_HUMANOID
from ..dr.doraemon import doraemon_update

# Names
MASS_BODY_NAMES = [
    "right_thigh", "right_shin", "right_foot",
    "left_thigh", "left_shin", "left_foot",
]
FRIC_GEOM_NAMES = ["floor", "right_foot", "left_foot"]
DAMP_JOINT_NAMES = [
    "right_hip_x", "right_hip_z", "right_hip_y", "right_knee",
    "left_hip_x", "left_hip_z", "left_hip_y", "left_knee",
]

# MuJoCo joint type codes:
# 0=FREE, 1=BALL, 2=SLIDE, 3=HINGE
_JOINT_DOF_COUNT = {0: 6, 1: 3, 2: 1, 3: 1}

# Types
ScalarRange = Tuple[float, float]
DRRanges = Dict[str, Dict[int, ScalarRange]]


class CustomHumanoid(GymHumanoidEnv):
    def __init__(
        self,
        domain: Optional[str] = None,
        target_setup: Optional[str] = None,
        xml_file: Optional[str] = None,
        **kwargs,
    ):
        # Use the local humanoid.xml by default (aligned with CustomHopper).
        if xml_file is None:
            xml_file = os.path.join(os.path.dirname(__file__), "assets", "humanoid.xml")

        # Align with CustomHopper: make env picklable (SB3 compatibility).
        utils.EzPickle.__init__(
            self,
            domain=domain,
            target_setup=target_setup,
            xml_file=xml_file,
            **kwargs,
        )

        # Important: pass xml_file to the superclass.
        super().__init__(xml_file=xml_file, **kwargs)

        self.domain = domain
        self.target_setup = target_setup

        # --- Map names -> indices once (robust across small changes) ---
        self.MASS_BODY_IDXS = self._resolve_body_idxs(MASS_BODY_NAMES)
        self.FRIC_GEOM_IDXS = self._resolve_geom_idxs(FRIC_GEOM_NAMES)
        self.DAMP_DOF_IDXS = self._resolve_dof_idxs_from_joints(DAMP_JOINT_NAMES)

        # Filter out indices with baseline == 0.
        self.MASS_BODY_IDXS = tuple(
            i for i in self.MASS_BODY_IDXS if float(self.model.body_mass[i]) != 0.0
        )
        self.FRIC_GEOM_IDXS = tuple(
            i for i in self.FRIC_GEOM_IDXS if float(self.model.geom_friction[i, 0]) != 0.0
        )
        self.DAMP_DOF_IDXS = tuple(
            i for i in self.DAMP_DOF_IDXS if float(self.model.dof_damping[i]) != 0.0
        )

        # Base parameters (XML baseline)
        self.base_masses = np.copy(self.model.body_mass)
        self.base_geom_friction = np.copy(self.model.geom_friction)
        self.base_dof_damping = np.copy(self.model.dof_damping)

        # Apply explicit target setup (NO DR on target).
        if self.domain == "target":
            if self.target_setup is None:
                raise ValueError("Target env requires target_setup (T1..T5)")
            self.apply_target_setup(self.target_setup)

        # Baseline for this env instance (source baseline or target baseline)
        self.env_base_masses = np.copy(self.model.body_mass)
        self.env_base_geom_friction = np.copy(self.model.geom_friction)
        self.env_base_dof_damping = np.copy(self.model.dof_damping)

        # DR configuration
        self.dr_method: str = "none"  # "none", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"
        self.dr_config: Dict[str, Any] = {}
        self._steps_seen: int = 0
        self._episodes_seen: int = 0

        # DORAEMON state
        self._doraemon_phi: Dict[Tuple[str, int], Tuple[float, float]] = {}
        self._doraemon_support: Dict[Tuple[str, int], Tuple[float, float]] = {}
        self._doraemon_data: List[Tuple[Dict[Tuple[str, int], float], int]] = []
        self._doraemon_log: List[Dict[str, Any]] = []
        self._last_dr_sample: Dict[Tuple[str, int], float] = {}

        # ADR-paper boundary state + buffers
        self._adr_boundary_active: bool = False
        self._adr_boundary_idx: Optional[Tuple[str, int]] = None
        self._adr_boundary_side: Optional[str] = None  # "low" or "high"

        self._adr_buf_low: Dict[Tuple[str, int], List[float]] = {}
        self._adr_buf_high: Dict[Tuple[str, int], List[float]] = {}

        # ADR logging
        self._adr_log: List[Dict[str, Any]] = []

        # Optional debug prints (keep the same spirit as CustomHopper)
        if os.environ.get("RL_PRINT_ENV_SUMMARY", "0") == "1":
            self._print_env_summary()

    def _print_env_summary(self) -> None:
        print("\n===ENV SUMMARY ===")
        print(f"domain={self.domain}, target_setup={self.target_setup}")

        print("Bodies (mass) [randomized subset]:")
        for i in self.MASS_BODY_IDXS:
            name = self.model.body(int(i)).name
            print(f"  body {int(i):2d}: {name:>14s} mass={float(self.model.body_mass[int(i)]):.6f}")

        print("\nGeoms (friction slide component) [randomized subset]:")
        for i in self.FRIC_GEOM_IDXS:
            name = self.model.geom(int(i)).name
            fr = self.model.geom_friction[int(i)]
            print(f"  geom {int(i):2d}: {name:>14s} friction=[{fr[0]:.6g}, {fr[1]:.6g}, {fr[2]:.6g}]")

        print("\nDOF damping [randomized subset]:")
        for i in self.DAMP_DOF_IDXS:
            print(f"  dof {int(i):2d}: damping={float(self.model.dof_damping[int(i)]):.6f}")
        print("=======\n")

    # -----------------------------
    # Name resolution helpers
    def _resolve_body_idxs(self, names: List[str]) -> Tuple[int, ...]:
        out = []
        for i in range(self.model.nbody):
            n = self.model.body(i).name
            if n in names:
                out.append(i)
        missing = [n for n in names if n not in {self.model.body(i).name for i in range(self.model.nbody)}]
        if missing:
            raise ValueError(f"Missing body names in model: {missing}")
        return tuple(out)

    def _resolve_geom_idxs(self, names: List[str]) -> Tuple[int, ...]:
        out = []
        for i in range(self.model.ngeom):
            n = self.model.geom(i).name
            if n in names:
                out.append(i)
        missing = [n for n in names if n not in {self.model.geom(i).name for i in range(self.model.ngeom)}]
        if missing:
            raise ValueError(f"Missing geom names in model: {missing}")
        return tuple(out)

    def _resolve_dof_idxs_from_joints(self, joint_names: List[str]) -> Tuple[int, ...]:
        # Map joint -> dof indices via jnt_dofadr + joint type dof count
        name_to_j = {}
        for j in range(self.model.njnt):
            name_to_j[self.model.joint(j).name] = j

        missing = [n for n in joint_names if n not in name_to_j]
        if missing:
            raise ValueError(f"Missing joint names in model: {missing}")

        dofs: List[int] = []
        for n in joint_names:
            j = int(name_to_j[n])
            jtype = int(self.model.jnt_type[j])
            dof_adr = int(self.model.jnt_dofadr[j])
            dof_count = int(_JOINT_DOF_COUNT.get(jtype, 0))
            dofs.extend(list(range(dof_adr, min(dof_adr + dof_count, self.model.nv))))
        # Deduplicate but keep stable order
        out = []
        seen = set()
        for d in dofs:
            if d not in seen:
                out.append(d)
                seen.add(d)
        return tuple(out)

    # -----------------------------
    # Target setups (NO DR)
    def apply_target_setup(self, setup_name: str) -> None:
        if setup_name not in TARGET_SETUPS_HUMANOID:
            raise ValueError(f"Unknown target setup {setup_name}. Choose from {list(TARGET_SETUPS_HUMANOID.keys())}")
        cfg = TARGET_SETUPS_HUMANOID[setup_name]

        # masses: apply per-body multipliers (only chosen legs)
        for bidx, mult in cfg.get("mass_mult", {}).items():
            bidx = int(bidx)
            if bidx not in self.MASS_BODY_IDXS:
                continue
            self.model.body_mass[bidx] = self.base_masses[bidx] * float(mult)

        # friction (sliding only): apply per-geom multipliers to component 0
        for gidx, mult in cfg.get("friction_slide_mult", {}).items():
            gidx = int(gidx)
            if gidx not in self.FRIC_GEOM_IDXS:
                continue
            self.model.geom_friction[gidx, 0] = self.base_geom_friction[gidx, 0] * float(mult)

        # damping: apply per-dof multipliers (only chosen dofs, only if base > 0)
        for didx, mult in cfg.get("damping_mult", {}).items():
            didx = int(didx)
            if didx not in self.DAMP_DOF_IDXS:
                continue
            base_val = float(self.base_dof_damping[didx])
            if base_val == 0.0:
                continue
            self.model.dof_damping[didx] = base_val * float(mult)

    # -----------------------------
    # DR API (same contract as CustomHopper)
    def set_dr(self, method: str, config: Optional[Dict[str, Any]] = None) -> None:
        if config is None:
            config = {}

        if self.domain == "target" and method != "none":
            raise ValueError("DR must not be enabled on target envs. Evaluate target with dr_method='none'.")

        if method not in {"none", "udr", "cdr", "adr_simple", "adr_paper", "doraemon"}:
            raise ValueError(f"Unknown DR method: {method}")

        self.dr_method = method
        self.dr_config = deepcopy(config)

        # Reset ADR state/logs when method changes
        self._adr_log = []
        self._adr_boundary_active = False
        self._adr_boundary_idx = None
        self._adr_boundary_side = None
        self._adr_buf_low = {}
        self._adr_buf_high = {}

        # Reset DORAEMON state/logs
        self._doraemon_phi = {}
        self._doraemon_support = {}
        self._doraemon_data = []
        self._doraemon_log = []
        self._last_dr_sample = {}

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
                idx = int(idx)
                if idx not in self.MASS_BODY_IDXS:
                    raise ValueError(f"{name}: mass idx={idx} not allowed (only {self.MASS_BODY_IDXS})")
                # baseline != 0 enforced earlier
                out["mass"][idx] = _val_range(lo, hi, f"{name}.mass[{idx}]")

            for idx, (lo, hi) in fric.items():
                idx = int(idx)
                if idx not in self.FRIC_GEOM_IDXS:
                    raise ValueError(f"{name}: friction geom idx={idx} not allowed (only {self.FRIC_GEOM_IDXS})")
                out["friction"][idx] = _val_range(lo, hi, f"{name}.friction[{idx}]")

            for idx, (lo, hi) in damp.items():
                idx = int(idx)
                if idx not in self.DAMP_DOF_IDXS:
                    raise ValueError(f"{name}: damping dof idx={idx} not allowed (only {self.DAMP_DOF_IDXS})")
                if float(self.env_base_dof_damping[idx]) == 0.0:
                    raise ValueError(f"{name}: damping dof {idx} has base 0, cannot use multipliers")
                out["damping"][idx] = _val_range(lo, hi, f"{name}.damping[{idx}]")

            if method != "none":
                if len(out["mass"]) + len(out["friction"]) + len(out["damping"]) == 0:
                    raise ValueError(f"{name}: empty ranges (nothing to randomize)")
            return out

        def validate_support(r: Any, name: str) -> DRRanges:
            return validate_ranges(r, name)

        if method == "none":
            if config != {}:
                raise ValueError("DR method 'none' should use empty config {}")

        if method == "udr":
            self.dr_config["ranges"] = validate_ranges(self.dr_config.get("ranges"), "UDR")

        if method == "cdr":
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

            self.dr_config.setdefault("mass_idxs", list(self.MASS_BODY_IDXS))
            self.dr_config.setdefault("friction_geom_idxs", list(self.FRIC_GEOM_IDXS))
            self.dr_config.setdefault("damping_dof_idxs", list(self.DAMP_DOF_IDXS))
            self.dr_config.setdefault("schedule", "linear")

        if method == "adr_simple":
            self.dr_config["ranges"] = validate_ranges(self.dr_config.get("ranges"), "ADR_SIMPLE")
            self.dr_config.setdefault("expand_step", 0.02)
            self.dr_config.setdefault("shrink_step", 0.02)
            self.dr_config.setdefault("clip_low", 0.30)
            self.dr_config.setdefault("clip_high", 1.80)
            self.dr_config.setdefault("min_width", 0.02)

            self.dr_config.setdefault("w_survival", 0.5)
            self.dr_config.setdefault("ret_scale", 1000.0)
            self.dr_config.setdefault("success_threshold", 0.75)

        if method == "adr_paper":
            self.dr_config["ranges"] = validate_ranges(self.dr_config.get("ranges"), "ADR_PAPER")
            self.dr_config.setdefault("pb", 0.2)
            self.dr_config.setdefault("buffer_size", 10)
            self.dr_config.setdefault("tL", 0.55)
            self.dr_config.setdefault("tH", 0.75)
            self.dr_config.setdefault("delta", 0.02)
            self.dr_config.setdefault("clip_low", 0.30)
            self.dr_config.setdefault("clip_high", 1.80)
            self.dr_config.setdefault("min_width", 0.02)

            self.dr_config.setdefault("w_survival", 0.5)
            self.dr_config.setdefault("ret_scale", 1000.0)

            for key in self._all_adr_boundary_keys():
                self._adr_buf_low[key] = []
                self._adr_buf_high[key] = []

        if method == "doraemon":
            self.dr_config["support"] = validate_support(self.dr_config.get("support"), "DORAEMON")

            self.dr_config.setdefault("alpha", 0.5)
            self.dr_config.setdefault("eps_kl", 0.01)
            self.dr_config.setdefault("K", 50)
            self.dr_config.setdefault("beta_init", 15.0)

            # Paper success indicator σ(τ): y = 1{J(τ) >= J_LB}.
            self.dr_config.setdefault("J_LB", 5000.0)

            support: DRRanges = self.dr_config["support"]
            self._doraemon_support = {}
            for group in ["mass", "friction", "damping"]:
                for idx, (lo, hi) in support.get(group, {}).items():
                    self._doraemon_support[(group, int(idx))] = (float(lo), float(hi))

            init_ab = float(self.dr_config.get("beta_init", 100.0))
            self._doraemon_phi = {k: (init_ab, init_ab) for k in self._doraemon_support.keys()}
            self._doraemon_data = []
            self._doraemon_log = []

    def get_dr_ranges(self) -> DRRanges:
        if self.dr_method == "udr":
            return deepcopy(self.dr_config.get("ranges", {}))
        if self.dr_method == "cdr":
            return self._cdr_compute_ranges()
        if self.dr_method in {"adr_simple", "adr_paper"}:
            return deepcopy(self.dr_config.get("ranges", {}))
        if self.dr_method == "doraemon":
            return deepcopy(self.dr_config.get("support", {}))
        return {"mass": {}, "friction": {}, "damping": {}}

    def get_adr_log(self) -> List[Dict[str, Any]]:
        return list(self._adr_log)

    def get_doraemon_log(self) -> List[Dict[str, Any]]:
        return list(self._doraemon_log)

    def on_episode_end(self, episode_return: float, episode_len: int, truncated: bool = False) -> None:
        self._episodes_seen += 1

        if self.dr_method in {"adr_simple", "adr_paper"}:
            score = self._adr_score(float(episode_return), int(episode_len), bool(truncated))
            entry: Dict[str, Any] = {
                "episode": int(self._episodes_seen),
                "method": str(self.dr_method),
                "score": float(score),
                "truncated": bool(truncated),
                "boundary": bool(self._adr_boundary_active),
                "boundary_key": self._adr_boundary_idx,
                "boundary_side": self._adr_boundary_side,
            }

            if self.dr_method == "adr_simple":
                thr = float(self.dr_config.get("success_threshold", 0.75))
                entry["success_threshold"] = thr
                entry["success"] = bool(score >= thr)
            else:
                tL = float(self.dr_config.get("tL", 0.55))
                tH = float(self.dr_config.get("tH", 0.75))
                entry["tL"] = tL
                entry["tH"] = tH
                if score >= tH:
                    entry["success"] = True
                elif score <= tL:
                    entry["success"] = False
                else:
                    entry["success"] = None

            self._adr_log.append(entry)

        if self.dr_method == "adr_simple":
            self._adr_simple_update(float(episode_return), int(episode_len), bool(truncated))
        elif self.dr_method == "adr_paper":
            self._adr_paper_update(float(episode_return), int(episode_len), bool(truncated))
        elif self.dr_method == "doraemon":
            self._doraemon_on_episode_end(float(episode_return), int(episode_len), bool(truncated))

    # -----------------------------
    # Reset hook: restore baseline, then apply DR once per episode (source only)
    def reset_model(self):
        # Restore env baseline (source baseline or target baseline)
        self.model.body_mass[:] = self.env_base_masses
        self.model.geom_friction[:] = self.env_base_geom_friction
        self.model.dof_damping[:] = self.env_base_dof_damping

        # Reset boundary state (ADR-paper)
        self._adr_boundary_active = False
        self._adr_boundary_idx = None
        self._adr_boundary_side = None

        # Apply DR (once per episode)
        if self.domain == "source" and self.dr_method != "none":
            self._last_dr_sample = {}
            self._apply_domain_randomization()

        # IMPORTANT: now call the standard Humanoid-v5 reset_model to set state noise etc.
        # (This is the "standard code from documentation".)
        return super().reset_model()

    # -----------------------------
    # DR core dispatch (unchanged logic from CustomHopper)
    def _apply_domain_randomization(self) -> None:
        if self.dr_method == "udr":
            self._apply_ranges(self.dr_config["ranges"])
        elif self.dr_method == "cdr":
            self._apply_ranges(self._cdr_compute_ranges())
        elif self.dr_method == "adr_simple":
            self._apply_ranges(self.dr_config["ranges"])
        elif self.dr_method == "adr_paper":
            self._adr_paper_sample_and_apply()
        elif self.dr_method == "doraemon":
            self._doraemon_sample_and_apply()
        else:
            raise RuntimeError(f"Invalid dr_method: {self.dr_method}")

    def _doraemon_success_indicator(self, episode_return: float, episode_len: int, truncated: bool) -> int:
        # Paper-style: y = 1{J(\tau) >= J_LB}.
        _ = episode_len
        _ = truncated
        thr = float(self.dr_config["J_LB"])
        return int(float(episode_return) >= thr)

    def _doraemon_sample_and_apply(self) -> None:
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

            if group == "mass" and idx in self.MASS_BODY_IDXS and float(self.env_base_masses[idx]) != 0.0:
                masses[idx] = self.env_base_masses[idx] * mult
            elif group == "friction" and idx in self.FRIC_GEOM_IDXS and float(self.env_base_geom_friction[idx, 0]) != 0.0:
                fric[idx, 0] = self.env_base_geom_friction[idx, 0] * mult
            elif group == "damping" and idx in self.DAMP_DOF_IDXS and float(self.env_base_dof_damping[idx]) != 0.0:
                damp[idx] = self.env_base_dof_damping[idx] * mult

        self.model.body_mass[:] = masses
        self.model.geom_friction[:] = fric
        self.model.dof_damping[:] = damp

    def _doraemon_on_episode_end(self, episode_return: float, episode_len: int, truncated: bool) -> None:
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

        # Scipy-based solver matches paper optimization directly.
        phi_new, diag = doraemon_update(
            phi=self._doraemon_phi,
            support=self._doraemon_support,
            data=list(self._doraemon_data),
            alpha=alpha,
            eps_kl=eps_kl,
        )

        # Summary statistics of Beta parameters (for plotting alpha/beta evolution).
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
                "J_LB": float(self.dr_config["J_LB"]),
            }
        )

        self._doraemon_phi = dict(phi_new)
        self._doraemon_data = []

    def _apply_ranges(self, ranges: DRRanges) -> None:
        masses = np.copy(self.env_base_masses)
        fric = np.copy(self.env_base_geom_friction)
        damp = np.copy(self.env_base_dof_damping)

        # Mass multipliers
        for bidx, (lo, hi) in ranges.get("mass", {}).items():
            bidx = int(bidx)
            if bidx in self.MASS_BODY_IDXS and float(self.env_base_masses[bidx]) != 0.0:
                masses[bidx] = self.env_base_masses[bidx] * self.np_random.uniform(lo, hi)

        # Friction sliding multipliers (component 0 only)
        for gidx, (lo, hi) in ranges.get("friction", {}).items():
            gidx = int(gidx)
            if gidx in self.FRIC_GEOM_IDXS and float(self.env_base_geom_friction[gidx, 0]) != 0.0:
                fric[gidx, 0] = self.env_base_geom_friction[gidx, 0] * self.np_random.uniform(lo, hi)

        # Damping multipliers
        for didx, (lo, hi) in ranges.get("damping", {}).items():
            didx = int(didx)
            if didx in self.DAMP_DOF_IDXS and float(self.env_base_dof_damping[didx]) != 0.0:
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

        mass_idxs = [int(i) for i in cfg.get("mass_idxs", list(self.MASS_BODY_IDXS))]
        fric_idxs = [int(i) for i in cfg.get("friction_geom_idxs", list(self.FRIC_GEOM_IDXS))]
        damp_idxs = [int(i) for i in cfg.get("damping_dof_idxs", list(self.DAMP_DOF_IDXS))]

        out: DRRanges = {"mass": {}, "friction": {}, "damping": {}}
        for i in mass_idxs:
            if i in self.MASS_BODY_IDXS and float(self.env_base_masses[i]) != 0.0:
                out["mass"][i] = (lo, hi)
        for i in fric_idxs:
            if i in self.FRIC_GEOM_IDXS and float(self.env_base_geom_friction[i, 0]) != 0.0:
                out["friction"][i] = (lo, hi)
        for i in damp_idxs:
            if i in self.DAMP_DOF_IDXS and float(self.env_base_dof_damping[i]) != 0.0:
                out["damping"][i] = (lo, hi)
        return out

    # Step counter (needed for CDR)
    def step(self, action):
        self._steps_seen += 1
        return super().step(action)

    # -----------------------------
    # ADR scoring + updates (copied logic from CustomHopper)
    def _adr_score(self, episode_return: float, episode_len: int, truncated: bool) -> float:
        cfg = self.dr_config
        w_surv = float(cfg.get("w_survival", 0.5))
        ret_scale = float(cfg.get("ret_scale", 1000.0))
        horizon = float(cfg.get("horizon", 1000.0))  # Humanoid-v5 default TimeLimit is usually 1000
        if horizon <= 0:
            horizon = 1000.0

        surv = min(1.0, float(episode_len) / horizon)
        if truncated:
            surv = 1.0

        ret_score = float(np.tanh(episode_return / max(1e-6, ret_scale)))
        score = w_surv * surv + (1.0 - w_surv) * ret_score
        return float(np.clip(score, 0.0, 1.0))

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

    def _all_adr_boundary_keys(self) -> List[Tuple[str, int]]:
        keys: List[Tuple[str, int]] = []
        for i in self.MASS_BODY_IDXS:
            keys.append(("mass", int(i)))
        for i in self.FRIC_GEOM_IDXS:
            keys.append(("friction", int(i)))
        for i in self.DAMP_DOF_IDXS:
            if float(self.env_base_dof_damping[int(i)]) != 0.0:
                keys.append(("damping", int(i)))
        return keys

    def _adr_paper_sample_and_apply(self) -> None:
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

            for group in ["mass", "friction", "damping"]:
                for idx, (lo, hi) in ranges.get(group, {}).items():
                    idx = int(idx)
                    mult = (lo if side == "low" else hi) if (group, idx) == key else self.np_random.uniform(lo, hi)

                    if group == "mass" and idx in self.MASS_BODY_IDXS and float(self.env_base_masses[idx]) != 0.0:
                        masses[idx] = self.env_base_masses[idx] * mult
                    elif group == "friction" and idx in self.FRIC_GEOM_IDXS and float(self.env_base_geom_friction[idx, 0]) != 0.0:
                        fric[idx, 0] = self.env_base_geom_friction[idx, 0] * mult
                    elif group == "damping" and idx in self.DAMP_DOF_IDXS and float(self.env_base_dof_damping[idx]) != 0.0:
                        damp[idx] = self.env_base_dof_damping[idx] * mult
        else:
            self._adr_boundary_active = False
            self._adr_boundary_idx = None
            self._adr_boundary_side = None

            for group in ["mass", "friction", "damping"]:
                for idx, (lo, hi) in ranges.get(group, {}).items():
                    idx = int(idx)
                    mult = self.np_random.uniform(lo, hi)
                    if group == "mass" and idx in self.MASS_BODY_IDXS and float(self.env_base_masses[idx]) != 0.0:
                        masses[idx] = self.env_base_masses[idx] * mult
                    elif group == "friction" and idx in self.FRIC_GEOM_IDXS and float(self.env_base_geom_friction[idx, 0]) != 0.0:
                        fric[idx, 0] = self.env_base_geom_friction[idx, 0] * mult
                    elif group == "damping" and idx in self.DAMP_DOF_IDXS and float(self.env_base_dof_damping[idx]) != 0.0:
                        damp[idx] = self.env_base_dof_damping[idx] * mult

        self.model.body_mass[:] = masses
        self.model.geom_friction[:] = fric
        self.model.dof_damping[:] = damp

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

        if avg >= tH:
            if side == "low":
                lo2, hi2 = max(clip_low, lo - delta), hi
            else:
                lo2, hi2 = lo, min(clip_high, hi + delta)
        elif avg <= tL:
            if side == "low":
                lo2, hi2 = min(lo + delta, hi - min_width), hi
            else:
                lo2, hi2 = lo, max(hi - delta, lo + min_width)
        else:
            return

        if hi2 - lo2 < min_width:
            mid = 0.5 * (lo2 + hi2)
            lo2 = max(clip_low, mid - 0.5 * min_width)
            hi2 = min(clip_high, mid + 0.5 * min_width)
            if hi2 <= lo2:
                hi2 = min(clip_high, lo2 + min_width)

        new_ranges = deepcopy(ranges)
        new_ranges[group][idx] = (float(lo2), float(hi2))
        cfg["ranges"] = new_ranges

    # Optional debug snapshot (like your Hopper)
    def get_parameters_snapshot(self) -> Dict[str, Any]:
        return {
            "masses": np.array(self.model.body_mass, dtype=float).tolist(),
            "friction_slide": np.array(self.model.geom_friction[:, 0], dtype=float).tolist(),
            "damping": np.array(self.model.dof_damping, dtype=float).tolist(),
        }


# Gym registration
gym.register(
    id="CustomHumanoid-source-v0",
    entry_point="%s:CustomHumanoid" % __name__,
    max_episode_steps=1000,  # Humanoid-v5 typical horizon
    kwargs={"domain": "source"},
)

for _setup in TARGET_SETUPS_HUMANOID.keys():
    gym.register(
        id=f"CustomHumanoid-target-{_setup}-v0",
        entry_point="%s:CustomHumanoid" % __name__,
        max_episode_steps=1000,
        kwargs={"domain": "target", "target_setup": _setup},
    )
