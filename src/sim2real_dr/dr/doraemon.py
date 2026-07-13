"""DORAEMON: Domain Randomization via Entropy Maximization (ICLR 2024).

This module implements the *distribution update* step of DORAEMON as described in the
paper (Eq. 4 / Eq. 5 / Eq. 6 and Algorithm 1).

We parameterize the dynamics distribution as independent univariate Beta distributions over
fixed bounded supports, optimize entropy under a success constraint, and use a KL trust region.
If the current distribution is estimated infeasible, we run the backup optimization (Eq. 6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple, Any

import numpy as np
from scipy import special, optimize

Key = Tuple[str, int]  # (group, idx)

@dataclass
class DoraemonDiagnostics:
    update_type: str  # "entropy_max", "entropy_max_from_backup", "backup_only", "noupdate"
    g_old: float
    g_new: float
    entropy_old: float
    entropy_new: float
    kl_new_old: float
    success: bool
    message: str

def _beta_entropy(a: np.ndarray, b: np.ndarray) -> float:
    """Sum of differential entropies for Beta(a, b)."""
    # H(B) = ln B(a,b) - (a-1)psi(a) - (b-1)psi(b) + (a+b-2)psi(a+b)

    ln_beta = special.betaln(a, b)
    psi_a = special.digamma(a)
    psi_b = special.digamma(b)
    psi_ab = special.digamma(a + b)

    ent = ln_beta - (a - 1) * psi_a - (b - 1) * psi_b + (a + b - 2) * psi_ab
    return float(np.sum(ent))

def _beta_kl_sum(a_new: np.ndarray, b_new: np.ndarray,
                 a_old: np.ndarray, b_old: np.ndarray) -> float:
    """Sum of KL divergences KL(Beta_new || Beta_old)."""
    ln_beta_new = special.betaln(a_new, b_new)
    ln_beta_old = special.betaln(a_old, b_old)
    psi_a_new = special.digamma(a_new)
    psi_b_new = special.digamma(b_new)
    psi_ab_new = special.digamma(a_new + b_new)

    # KL = ln(B_old/B_new) + (a_new - a_old)psi(a_new) + ...
    term1 = ln_beta_old - ln_beta_new
    term2 = (a_new - a_old) * psi_a_new
    term3 = (b_new - b_old) * psi_b_new
    term4 = (a_old + b_old - a_new - b_new) * psi_ab_new

    return float(np.sum(term1 + term2 + term3 + term4))

def _beta_logpdf_vec(z: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Log PDF for multiple samples (N, D) under parameters a(D), b(D)."""
    # z: (N, D) in [0, 1]
    # a, b: (D,)
    # returns: (N,) sum of log pdfs across dimensions

    # Clip z for numerical stability
    z = np.clip(z, 1e-6, 1.0 - 1e-6)

    # log B(z|a,b) = (a-1)ln(z) + (b-1)ln(1-z) - ln B(a,b)
    ln_beta = special.betaln(a, b) # (D,)

    log_z = np.log(z)
    log_1_z = np.log(1.0 - z)

    # Broadcast: (D,) * (N, D) -> (N, D)
    log_probs = (a - 1) * log_z + (b - 1) * log_1_z - ln_beta
    return np.sum(log_probs, axis=1) # Sum over dimensions -> (N,)

# Core Update Logic
def doraemon_update(
    phi: Mapping[Key, Tuple[float, float]],
    support: Mapping[Key, Tuple[float, float]],
    data: List[Tuple[Dict[Key, float], int]],
    alpha: float,
    eps_kl: float,
) -> Tuple[Dict[Key, Tuple[float, float]], DoraemonDiagnostics]:
    """
    Solves the DORAEMON optimization problem.
    data: List of (params_dict, success_bool) pairs.
    alpha: Minimum required success probability.
    eps_kl: KL trust region radius.
    """

    if not data:
        # No data, no update
        return dict(phi), DoraemonDiagnostics(
            update_type="noupdate", g_old=0.0, g_new=0.0, entropy_old=0.0, entropy_new=0.0,
            kl_new_old=0.0, success=False, message="No data"
        )

    # 1. Vectorize Data & Parameters
    # Sort keys to ensure consistent ordering
    keys = sorted(phi.keys())
    D = len(keys)
    N = len(data)

    # Extract phi_old into arrays
    a_old = np.array([phi[k][0] for k in keys], dtype=np.float64)
    b_old = np.array([phi[k][1] for k in keys], dtype=np.float64)

    # Extract samples and normalize to [0,1]
    z_samples = np.zeros((N, D), dtype=np.float64)
    y_labels = np.zeros(N, dtype=np.float64)

    # To correctly map samples back to [0,1], we need the support
    for i, (p_map, y) in enumerate(data):
        y_labels[i] = float(y)
        for j, k in enumerate(keys):
            lo, hi = support[k]
            val = p_map[k]
            # Clip for safety if floating point issues exist
            clamped_val = min(max(val, lo), hi)
            if hi > lo:
                z_samples[i, j] = (clamped_val - lo) / (hi - lo)
            else:
                z_samples[i, j] = 0.5

    # Precompute log_pdf under old policy for IS weights denominator
    # log_pdf_old: (N,)
    lp_old = _beta_logpdf_vec(z_samples, a_old, b_old)

    # Optimization variable: x = [a1, b1, a2, b2, ... aD, bD]
    # Length 2D
    x0 = np.zeros(2*D, dtype=np.float64)
    x0[0::2] = a_old
    x0[1::2] = b_old

    # Beta shape parameters must be strictly positive.
    bounds = [(1e-3, None)] * (2 * D)

    # Helper to unpack x
    def unpack(x):
        a = x[0::2]
        b = x[1::2]
        return a, b

    def get_is_estimate(x):
        """Estimate success rate \hat G via IS (paper Eq. 5).
        """
        a, b = unpack(x)
        lp_new = _beta_logpdf_vec(z_samples, a, b)
        log_w = lp_new - lp_old

        # Plain IS (paper): unbiased in expectation, can exceed 1.0 for finite samples.
        # Use log-sum-exp stabilization.
        max_log_w = float(np.max(log_w))
        w_scaled = np.exp(log_w - max_log_w)
        # (1/N) * sum exp(log_w) * y = exp(max)/N * sum exp(log_w-max)*y
        return float((math.exp(max_log_w) * np.sum(w_scaled * y_labels)) / float(N))

    def calc_kl(x):
        a, b = unpack(x)
        return _beta_kl_sum(a, b, a_old, b_old)

    def calc_neg_entropy(x):
        a, b = unpack(x)
        # minimize neg_entropy <-> maximize entropy
        return -_beta_entropy(a, b)

    def calc_neg_success(x):
        return -get_is_estimate(x)

    def _solve(mode: str, x_start: np.ndarray, constraints) -> Tuple[np.ndarray, bool, str]:
        objective = calc_neg_entropy if mode == "entropy_max" else calc_neg_success

        res = optimize.minimize(
            objective,
            x_start,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 50, 'ftol': 1e-4, 'disp': False}
        )

        x_out = x_start
        ok = False
        msg = str(res.message)

        x_candidate = res.x
        g_check = get_is_estimate(x_candidate)
        kl_check = calc_kl(x_candidate)
        kl_tol = max(1e-9, 1e-6 * float(eps_kl))  # numerical tolerance only

        def accept_entropy() -> bool:
            return (g_check >= float(alpha) - 1e-6) and (kl_check <= float(eps_kl) + kl_tol)

        def accept_recovery() -> bool:
            return kl_check <= float(eps_kl) + kl_tol

        if res.success:
            if mode == "entropy_max":
                if accept_entropy():
                    x_out = x_candidate
                    ok = True
                else:
                    msg += " (Rejected: constraint violation)"
            else:
                if accept_recovery():
                    x_out = x_candidate
                    ok = True
                else:
                    msg += " (Rejected: KL violation)"
        else:
            # Sometimes SLSQP reports failure but provides a usable point.
            if mode == "entropy_max":
                if accept_entropy():
                    x_out = x_candidate
                    ok = True
                    msg += " (Acceptable)"
            else:
                if accept_recovery() and (calc_neg_success(x_candidate) < calc_neg_success(x_start)):
                    x_out = x_candidate
                    ok = True
                    msg += " (Partial Recovery)"

        return x_out, ok, msg

    # Mode selection with backup step (Eq. 6 + Alg. 1)
    g_old = get_is_estimate(x0)

    # 1) If current distribution is estimated infeasible, solve backup problem first (Eq. 6).
    if g_old < float(alpha):
        x_backup, ok_b, msg_b = _solve(
            mode="backup",
            x_start=x0,
            constraints=[{'type': 'ineq', 'fun': lambda x: float(eps_kl) - calc_kl(x)}],
        )
        g_backup = get_is_estimate(x_backup)

        # If still infeasible, stop here (paper: backtrack within trust region).
        if g_backup < float(alpha):
            x_final = x_backup
            success = ok_b
            msg = msg_b
            mode = "backup_only"
        else:
            # 2) If recovery makes us feasible, perform entropy maximization starting from backup.
            x_ent, ok_e, msg_e = _solve(
                mode="entropy_max",
                x_start=x_backup,
                constraints=[
                    {'type': 'ineq', 'fun': lambda x: get_is_estimate(x) - float(alpha)},
                    {'type': 'ineq', 'fun': lambda x: float(eps_kl) - calc_kl(x)},
                ],
            )
            x_final = x_ent
            success = ok_e
            msg = msg_e + " (Start=backup)"
            mode = "entropy_max_from_backup"
    else:
        # Standard case: maximize entropy from current distribution.
        x_ent, ok_e, msg_e = _solve(
            mode="entropy_max",
            x_start=x0,
            constraints=[
                {'type': 'ineq', 'fun': lambda x: get_is_estimate(x) - float(alpha)},
                {'type': 'ineq', 'fun': lambda x: float(eps_kl) - calc_kl(x)},
            ],
        )
        x_final = x_ent
        success = ok_e
        msg = msg_e
        mode = "entropy_max"

    # Results
    a_final, b_final = unpack(x_final)

    phi_new = {}
    for i, k in enumerate(keys):
        phi_new[k] = (float(a_final[i]), float(b_final[i]))

    ent_old = _beta_entropy(a_old, b_old)
    ent_new = _beta_entropy(a_final, b_final)
    g_fin = get_is_estimate(x_final)
    kl_fin = calc_kl(x_final)

    return phi_new, DoraemonDiagnostics(
        update_type=mode,
        g_old=float(g_old),
        g_new=float(g_fin),
        entropy_old=float(ent_old),
        entropy_new=float(ent_new),
        kl_new_old=float(kl_fin),
        success=success,
        message=msg,
    )
