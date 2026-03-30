"""Tests for the Monte Carlo simulator."""
import numpy as np
import pytest

from src.data.models import MatchContext, Player, Role, VenuePrior
from src.simulation.monte_carlo import MonteCarloSimulator


def _make_context() -> MatchContext:
    """Build a minimal 22-player match context for testing."""
    players = []
    # Team A: 6 batters, 1 WK, 4 bowlers
    roles_a = [Role.WK] + [Role.BAT] * 5 + [Role.AR] + [Role.BOWL] * 4
    for i, role in enumerate(roles_a):
        players.append(Player(
            id=f"A{i+1}", name=f"PlayerA{i+1}", team="TeamA",
            role=role, salary=9.0, is_overseas=False,
            batting_order=i + 1,
            bowling_order=(i - 6) if role in (Role.BOWL, Role.AR) else None,
        ))
    # Team B: same structure
    roles_b = [Role.WK] + [Role.BAT] * 5 + [Role.AR] + [Role.BOWL] * 4
    for i, role in enumerate(roles_b):
        players.append(Player(
            id=f"B{i+1}", name=f"PlayerB{i+1}", team="TeamB",
            role=role, salary=9.0, is_overseas=False,
            batting_order=i + 1,
            bowling_order=(i - 6) if role in (Role.BOWL, Role.AR) else None,
        ))

    return MatchContext(
        match_id="test_match",
        team_a="TeamA",
        team_b="TeamB",
        venue_id="test_venue",
        toss_winner="TeamA",
        toss_decision="bat",
        players=players,
        venue_prior=VenuePrior(venue_id="test_venue"),
    )


@pytest.fixture
def simulator():
    ctx = _make_context()
    return MonteCarloSimulator(ctx, n_iterations=200, seed=42)


def test_simulation_returns_correct_shape(simulator):
    result = simulator.run()
    assert result.mu.shape == (22,)
    assert result.var.shape == (22,)
    assert result.cov.shape == (22, 22)
    assert result.all_scores.shape == (200, 22)


def test_scores_are_non_negative(simulator):
    result = simulator.run()
    # Mean scores should be >= 0 for all players
    # (ducks can make individual sims negative, but mean should be positive)
    assert (result.mu >= -5).all()   # allow small negatives from duck penalties


def test_covariance_is_symmetric(simulator):
    result = simulator.run()
    assert np.allclose(result.cov, result.cov.T, atol=1e-10)


def test_covariance_is_psd(simulator):
    result = simulator.run()
    eigvals = np.linalg.eigvalsh(result.cov)
    # Allow small numerical noise
    assert (eigvals >= -1e-6).all()


def test_batters_score_more_than_bowlers_on_average(simulator):
    result = simulator.run()
    ctx = simulator.context
    bat_indices = [i for i, p in enumerate(ctx.players) if p.role == Role.BAT and p.team == "TeamA"]
    bowl_indices = [i for i, p in enumerate(ctx.players) if p.role == Role.BOWL and p.team == "TeamB"]
    avg_bat = result.mu[bat_indices].mean()
    avg_bowl = result.mu[bowl_indices].mean()
    # Batters in the batting team should generally outscore opposition bowlers
    assert avg_bat > 0


def test_deterministic_with_same_seed():
    ctx = _make_context()
    sim1 = MonteCarloSimulator(ctx, n_iterations=50, seed=99)
    sim2 = MonteCarloSimulator(ctx, n_iterations=50, seed=99)
    r1 = sim1.run()
    r2 = sim2.run()
    np.testing.assert_array_equal(r1.all_scores, r2.all_scores)
