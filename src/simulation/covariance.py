"""
Covariance matrix utilities.

Provides:
  - Structural covariance priors based on cricket domain knowledge
    (before simulation data is available)
  - Shrinkage estimator that blends empirical covariance from the
    Monte Carlo sample with the structural prior (Ledoit-Wolf style)
  - Helpers for extracting the variance-adjusted expected score vector
    used by the optimizer
"""
from __future__ import annotations

import numpy as np

from src.data.models import Player, Role


# ── Structural prior ───────────────────────────────────────────────────────

def structural_covariance(players: list[Player]) -> np.ndarray:
    """
    Build an n×n structural covariance prior based on cricket roles.

    Key relationships encoded:
      - Opening bat vs opening bowler: negative correlation (-0.3σ)
      - WK and primary spinner: positive correlation (+0.2σ)
      - Same team batters (adjacent order): positive correlation (+0.15σ)
      - Bowlers on the same team: mild positive (shared conditions) (+0.10σ)
    """
    n = len(players)
    C = np.eye(n) * 25.0   # baseline variance ≈ 25 fantasy pts²

    for i, pi in enumerate(players):
        for j, pj in enumerate(players):
            if i == j:
                continue

            same_team = pi.team == pj.team

            # Opening bat vs opening bowler (different teams)
            if (
                not same_team
                and pi.role == Role.BAT and pi.batting_order in (1, 2)
                and pj.role == Role.BOWL and pj.bowling_order in (1, 2)
            ):
                C[i, j] = -8.0

            # WK + spinner (same team)
            elif same_team and pi.role == Role.WK and pj.role == Role.BOWL:
                C[i, j] = 6.0

            # Adjacent batters (same team)
            elif (
                same_team
                and pi.role in (Role.BAT, Role.WK, Role.AR)
                and pj.role in (Role.BAT, Role.WK, Role.AR)
                and pi.batting_order is not None and pj.batting_order is not None
                and abs(pi.batting_order - pj.batting_order) == 1
            ):
                C[i, j] = 5.0

            # Same-team bowlers
            elif same_team and pi.role == Role.BOWL and pj.role == Role.BOWL:
                C[i, j] = 3.0

    # Ensure symmetry
    C = (C + C.T) / 2
    # Ensure PSD via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(C)
    eigvals = np.maximum(eigvals, 1e-6)
    C = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return C


def shrinkage_covariance(
    empirical: np.ndarray,
    prior: np.ndarray,
    alpha: float = 0.3,
) -> np.ndarray:
    """
    Blend empirical Monte Carlo covariance with structural prior.

    C_final = (1 - alpha) * empirical + alpha * prior

    alpha = 0.3 gives 70% weight to the simulation, 30% to the prior.
    This reduces estimation error from finite simulation samples.
    """
    C = (1.0 - alpha) * empirical + alpha * prior
    # Ensure PSD
    eigvals, eigvecs = np.linalg.eigh(C)
    eigvals = np.maximum(eigvals, 1e-6)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def risk_adjusted_scores(
    mu: np.ndarray,
    cov: np.ndarray,
    lam: float,
) -> np.ndarray:
    """
    Return risk-penalised expected scores:
      adjusted_i = mu_i - lambda * sum_j(cov_ij)

    This is the diagonal of the marginal variance contribution,
    used as a per-player adjustment before the MILP solver.

    The full portfolio variance is handled in the optimizer's
    objective function via the quadratic term.
    """
    marginal_var = np.diag(cov)  # each player's own variance
    return mu - lam * marginal_var
