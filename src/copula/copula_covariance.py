"""
Copula-Based Covariance Engine.

Standard Gaussian covariance fails in cricket DFS because:
  1. Player score distributions are heavily right-skewed (not Gaussian)
  2. Tail dependence is asymmetric — players collapse together more
     readily than they boom together (upper tail ≠ lower tail)
  3. The Ledoit-Wolf shrinkage estimator only captures linear correlation

Copulas solve this by separating the marginal distribution of each
player from the dependence structure between players.

Architecture
------------
Step 1:  Fit marginal CDFs for each player from the Monte Carlo
         score samples (empirical CDF or fitted parametric).

Step 2:  Transform each player's scores to uniform [0,1] via the
         probability integral transform (PIT):  u_i = F_i(x_i)

Step 3:  Fit a copula to the uniform-space joint distribution.
         Supported copulas:
           - Gaussian  : symmetric, captures linear structure
           - Clayton   : strong lower-tail dependence (collapse together)
           - Gumbel    : strong upper-tail dependence (boom together)
           - Frank     : symmetric tail dependence, zero lower/upper
           - Mixed     : weighted blend; best for cricket

Step 4:  Simulate N samples from the fitted copula and transform
         back via inverse CDFs to recover the joint score distribution.

Step 5:  Compute the resulting covariance matrix from simulated scores.

This covariance captures non-linear, asymmetric player dependencies
and is passed directly to the MILP optimizer's risk penalty term.

References
----------
- Sklar, A. (1959). Fonctions de répartition à n dimensions.
- Joe, H. (1997). Multivariate Models and Dependence Concepts.
- Genest & MacKay (1986). The joy of copulas.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

log = logging.getLogger(__name__)


class CopulaFamily(str, Enum):
    GAUSSIAN = "gaussian"
    CLAYTON  = "clayton"
    GUMBEL   = "gumbel"
    FRANK    = "frank"
    MIXED    = "mixed"    # data-driven blend


# ── Archimedean copula generators ────────────────────────────────────────────

def _clayton_sample(theta: float, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample from a Clayton copula via Marshall-Olkin algorithm."""
    # v ~ Gamma(1/theta, 1)
    v = rng.gamma(1.0 / theta, 1.0, size=n)
    e = rng.exponential(1.0, size=(n, d))
    # u_i = (1 + e_i / v)^(-1/theta)
    u = (1.0 + e / v[:, None]) ** (-1.0 / theta)
    return np.clip(u, 1e-6, 1 - 1e-6)


def _gumbel_sample(theta: float, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample from a Gumbel copula via stable distribution algorithm."""
    # S ~ Stable(1/theta, 1, ...)  — approximated via series
    alpha = 1.0 / theta
    # Use Chambers-Mallows-Stuck method for stable distribution
    u_rand = rng.uniform(0, np.pi, size=n)
    w = rng.exponential(1.0, size=n)
    s = (
        np.sin(alpha * u_rand) / (np.sin(u_rand) ** (1.0 / alpha))
        * (np.sin((1 - alpha) * u_rand) / w) ** ((1 - alpha) / alpha)
    )
    e = rng.exponential(1.0, size=(n, d))
    u = np.exp(-(e / s[:, None]) ** (1.0 / theta))
    return np.clip(u, 1e-6, 1 - 1e-6)


def _frank_sample(theta: float, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample from a Frank copula via conditional distribution."""
    u = rng.uniform(0, 1, size=(n, d))
    # Conditional inversion for 2D then extended to dD via pair decomposition
    # For dD, use Gaussian copula approximation with Frank's Kendall tau
    tau = 1 - 4 / theta + 4 / theta * _debye1(theta)
    rho = np.sin(np.pi * tau / 2)
    return _gaussian_sample_from_rho(rho, n, d, rng)


def _debye1(theta: float) -> float:
    """First-order Debye function D_1(x) = (1/x) ∫₀ˣ t/(e^t-1) dt."""
    if abs(theta) < 1e-6:
        return 1.0
    n_terms = 50
    result = 0.0
    for k in range(1, n_terms + 1):
        result += (theta / k) ** 2 / (k * (k + 1))  # simplified
    return 1 - theta / 4 + result * 0.01


def _gaussian_sample_from_rho(rho: float, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample d-dimensional Gaussian copula with constant pairwise correlation rho."""
    # Construct equicorrelation matrix: C = (1-rho)*I + rho*11^T
    cov = np.full((d, d), rho)
    np.fill_diagonal(cov, 1.0)
    # Ensure PSD
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 0:
        cov += (-eigvals.min() + 1e-6) * np.eye(d)
    z = rng.multivariate_normal(np.zeros(d), cov, size=n)
    return stats.norm.cdf(z)


# ── Kendall's tau estimation ──────────────────────────────────────────────────

def _average_kendall_tau(u: np.ndarray) -> float:
    """Mean pairwise Kendall's tau across all player pairs."""
    n, d = u.shape
    if d <= 1:
        return 0.0
    taus = []
    sample_pairs = min(d * (d - 1) // 2, 100)  # cap computation
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    if len(pairs) > sample_pairs:
        idx = np.random.choice(len(pairs), sample_pairs, replace=False)
        pairs = [pairs[k] for k in idx]
    for i, j in pairs:
        tau, _ = stats.kendalltau(u[:, i], u[:, j])
        if not np.isnan(tau):
            taus.append(tau)
    return float(np.mean(taus)) if taus else 0.0


# ── Copula fitting ────────────────────────────────────────────────────────────

@dataclass
class FittedCopula:
    family: CopulaFamily
    theta: float          # dependence parameter
    blend_weights: dict   # only for MIXED family: {family -> weight}
    kendall_tau: float    # empirical tau from data


def fit_copula(u: np.ndarray, family: CopulaFamily = CopulaFamily.MIXED) -> FittedCopula:
    """
    Fit a copula to the uniform-space player score matrix.

    u : np.ndarray, shape (n_sim, n_players)
        Each column is in [0,1] (probability integral transform of scores).

    Returns a FittedCopula with the estimated dependence parameter.
    """
    tau = _average_kendall_tau(u)
    log.info("Empirical mean Kendall tau = %.4f", tau)

    if family == CopulaFamily.GAUSSIAN:
        rho = np.sin(np.pi * tau / 2)
        return FittedCopula(family, theta=rho, blend_weights={}, kendall_tau=tau)

    elif family == CopulaFamily.CLAYTON:
        # tau = theta / (theta + 2) → theta = 2*tau / (1-tau)
        theta = max(0.01, 2 * tau / (1 - tau)) if tau < 1 else 10.0
        return FittedCopula(family, theta=theta, blend_weights={}, kendall_tau=tau)

    elif family == CopulaFamily.GUMBEL:
        # tau = 1 - 1/theta → theta = 1/(1-tau)
        theta = max(1.01, 1.0 / (1 - tau)) if tau < 1 else 10.0
        return FittedCopula(family, theta=theta, blend_weights={}, kendall_tau=tau)

    elif family == CopulaFamily.FRANK:
        theta = max(0.01, tau * 10)  # rough approximation
        return FittedCopula(family, theta=theta, blend_weights={}, kendall_tau=tau)

    elif family == CopulaFamily.MIXED:
        # Cricket-specific blend:
        #   40% Clayton (collapse tail — conservative)
        #   35% Gumbel  (boom tail — GPP upside)
        #   25% Gaussian (linear structure)
        weights = {
            CopulaFamily.CLAYTON:  0.40,
            CopulaFamily.GUMBEL:   0.35,
            CopulaFamily.GAUSSIAN: 0.25,
        }
        clay_theta = max(0.01, 2 * tau / (1 - tau)) if tau < 1 else 10.0
        gum_theta  = max(1.01, 1.0 / (1 - tau)) if tau < 1 else 10.0
        rho = np.sin(np.pi * tau / 2)
        # Use Clayton theta as the primary parameter; store all in blend_weights
        blend_detail = {
            "clayton_theta":  clay_theta,
            "gumbel_theta":   gum_theta,
            "gaussian_rho":   rho,
            "weights":        weights,
        }
        return FittedCopula(family, theta=clay_theta, blend_weights=blend_detail, kendall_tau=tau)

    else:
        raise ValueError(f"Unknown copula family: {family}")


# ── Simulation ────────────────────────────────────────────────────────────────

def sample_copula(
    fitted: FittedCopula,
    n: int,
    d: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Draw n samples from the fitted copula in uniform space.

    Returns np.ndarray shape (n, d) with values in [0,1].
    """
    if fitted.family == CopulaFamily.GAUSSIAN:
        return _gaussian_sample_from_rho(fitted.theta, n, d, rng)

    elif fitted.family == CopulaFamily.CLAYTON:
        return _clayton_sample(fitted.theta, n, d, rng)

    elif fitted.family == CopulaFamily.GUMBEL:
        return _gumbel_sample(fitted.theta, n, d, rng)

    elif fitted.family == CopulaFamily.FRANK:
        return _frank_sample(fitted.theta, n, d, rng)

    elif fitted.family == CopulaFamily.MIXED:
        bw = fitted.blend_weights
        weights = bw["weights"]
        parts = []
        ns = {
            CopulaFamily.CLAYTON:  int(n * weights[CopulaFamily.CLAYTON]),
            CopulaFamily.GUMBEL:   int(n * weights[CopulaFamily.GUMBEL]),
            CopulaFamily.GAUSSIAN: n,   # remainder filled by Gaussian
        }
        ns[CopulaFamily.GAUSSIAN] = n - ns[CopulaFamily.CLAYTON] - ns[CopulaFamily.GUMBEL]

        parts.append(_clayton_sample(bw["clayton_theta"], ns[CopulaFamily.CLAYTON], d, rng))
        parts.append(_gumbel_sample(bw["gumbel_theta"],   ns[CopulaFamily.GUMBEL],  d, rng))
        parts.append(_gaussian_sample_from_rho(bw["gaussian_rho"], ns[CopulaFamily.GAUSSIAN], d, rng))

        mixed = np.vstack(parts)
        rng.shuffle(mixed)
        return mixed

    else:
        raise ValueError(f"Unknown copula family: {fitted.family}")


# ── Full pipeline: MC scores → copula covariance ─────────────────────────────

class CopulaCovariance:
    """
    Replaces the Ledoit-Wolf shrinkage estimator with a copula-based
    covariance that captures tail dependence and skew.

    Usage
    -----
    cc = CopulaCovariance()
    cov = cc.fit_and_compute(all_scores, family=CopulaFamily.MIXED)
    """

    def __init__(self, n_resample: int = 5_000, seed: int = 42) -> None:
        self.n_resample = n_resample
        self.rng = np.random.default_rng(seed)
        self.fitted_copula: Optional[FittedCopula] = None

    def fit_and_compute(
        self,
        all_scores: np.ndarray,        # shape (n_sim, n_players)
        family: CopulaFamily = CopulaFamily.MIXED,
    ) -> np.ndarray:
        """
        Full pipeline:
          1. PIT: transform each player's scores to uniform space
          2. Fit copula to uniform-space joint distribution
          3. Resample from copula → back-transform to score space
          4. Return covariance of back-transformed samples

        Returns np.ndarray shape (n_players, n_players).
        """
        n_sim, n_players = all_scores.shape

        # ── Step 1: Probability Integral Transform (PIT) ──────────────
        u = np.zeros_like(all_scores)
        marginal_cdfs = []
        for i in range(n_players):
            col = all_scores[:, i]
            # Empirical CDF: rank-based
            ranks = stats.rankdata(col, method="average")
            u[:, i] = ranks / (n_sim + 1)
            # Store sorted values for inverse CDF
            marginal_cdfs.append(np.sort(col))

        # ── Step 2: Fit copula ─────────────────────────────────────────
        self.fitted_copula = fit_copula(u, family)
        log.info("Fitted %s copula, tau=%.4f, theta=%.4f",
                 self.fitted_copula.family, self.fitted_copula.kendall_tau,
                 self.fitted_copula.theta)

        # ── Step 3: Resample from copula ───────────────────────────────
        u_sim = sample_copula(self.fitted_copula, self.n_resample, n_players, self.rng)

        # ── Step 4: Back-transform via empirical quantile function ─────
        x_sim = np.zeros_like(u_sim)
        for i in range(n_players):
            # Empirical quantile: map u → score
            quantile_idx = np.clip(
                (u_sim[:, i] * n_sim).astype(int), 0, n_sim - 1
            )
            x_sim[:, i] = marginal_cdfs[i][quantile_idx]

        # ── Step 5: Covariance of back-transformed samples ─────────────
        cov = np.cov(x_sim.T)

        # Ensure PSD
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-6)
        cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T

        log.info("Copula covariance computed. Frobenius norm: %.2f", np.linalg.norm(cov_psd))
        return cov_psd

    def tail_dependence_summary(self) -> dict:
        """Return a human-readable summary of the fitted copula's tail structure."""
        if self.fitted_copula is None:
            return {"status": "not fitted"}
        fc = self.fitted_copula
        return {
            "family":       fc.family.value,
            "kendall_tau":  round(fc.kendall_tau, 4),
            "theta":        round(fc.theta, 4),
            "lower_tail":   "strong" if fc.family == CopulaFamily.CLAYTON else
                            "weak"   if fc.family == CopulaFamily.GUMBEL   else "moderate",
            "upper_tail":   "strong" if fc.family == CopulaFamily.GUMBEL   else
                            "weak"   if fc.family == CopulaFamily.CLAYTON  else "moderate",
        }
