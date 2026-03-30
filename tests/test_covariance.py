"""Tests for covariance utilities."""
import numpy as np
import pytest

from src.data.models import Player, Role
from src.simulation.covariance import (
    structural_covariance,
    shrinkage_covariance,
    risk_adjusted_scores,
)


def _make_players():
    return [
        Player("bat1", "Opener1", "TeamA", Role.BAT, 10.0, batting_order=1),
        Player("bat2", "Opener2", "TeamA", Role.BAT, 9.5, batting_order=2),
        Player("wk1",  "Keeper",  "TeamA", Role.WK,  9.0, batting_order=3),
        Player("ar1",  "AllR",    "TeamA", Role.AR,  9.0, batting_order=6),
        Player("bowl1","BowlerA", "TeamB", Role.BOWL, 8.5, bowling_order=1),
        Player("bowl2","BowlerB", "TeamB", Role.BOWL, 8.0, bowling_order=2),
    ]


def test_structural_covariance_shape():
    players = _make_players()
    C = structural_covariance(players)
    assert C.shape == (len(players), len(players))


def test_structural_covariance_symmetric():
    players = _make_players()
    C = structural_covariance(players)
    assert np.allclose(C, C.T, atol=1e-10)


def test_structural_covariance_psd():
    players = _make_players()
    C = structural_covariance(players)
    eigvals = np.linalg.eigvalsh(C)
    assert (eigvals >= -1e-9).all()


def test_shrinkage_blends_matrices():
    n = 6
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    empirical = A @ A.T + np.eye(n)
    prior = np.eye(n) * 10.0
    blended = shrinkage_covariance(empirical, prior, alpha=0.5)
    # Should be PSD
    eigvals = np.linalg.eigvalsh(blended)
    assert (eigvals >= -1e-9).all()
    # Diagonal should be between the two
    for i in range(n):
        assert min(empirical[i, i], prior[i, i]) - 1 <= blended[i, i] <= max(empirical[i, i], prior[i, i]) + 1


def test_risk_adjusted_scores_reduces_high_variance():
    mu = np.array([50.0, 50.0])
    cov = np.array([[100.0, 0.0], [0.0, 4.0]])
    adj = risk_adjusted_scores(mu, cov, lam=0.1)
    # Player 0 has higher variance → lower adjusted score
    assert adj[0] < adj[1]


def test_risk_adjusted_scores_zero_lambda():
    mu = np.array([40.0, 60.0, 30.0])
    cov = np.eye(3) * 20.0
    adj = risk_adjusted_scores(mu, cov, lam=0.0)
    np.testing.assert_array_almost_equal(adj, mu)
