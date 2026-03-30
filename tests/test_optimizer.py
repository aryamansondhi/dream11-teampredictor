"""Tests for the MILP lineup optimizer."""
import numpy as np
import pytest

from src.data.models import Player, Role
from src.optimizer.solver import LineupOptimizer, optimize_lineup
from config.settings import ROLE_LIMITS, TEAM_SIZE


def _make_players(n_per_team: int = 11) -> list[Player]:
    """Create 22 players across 2 teams with valid role distribution."""
    players = []
    # Team A
    roles_a = [Role.WK, Role.BAT, Role.BAT, Role.BAT, Role.BAT, Role.BAT,
               Role.AR, Role.AR, Role.BOWL, Role.BOWL, Role.BOWL]
    for i, role in enumerate(roles_a):
        players.append(Player(
            id=f"A{i+1}", name=f"PlayerA{i+1}", team="TeamA",
            role=role, salary=9.0, is_overseas=(i < 2),
            batting_order=i + 1,
            bowling_order=(i - 7) if role in (Role.BOWL, Role.AR) else None,
        ))
    # Team B
    roles_b = [Role.WK, Role.BAT, Role.BAT, Role.BAT, Role.BAT, Role.BAT,
               Role.AR, Role.AR, Role.BOWL, Role.BOWL, Role.BOWL]
    for i, role in enumerate(roles_b):
        players.append(Player(
            id=f"B{i+1}", name=f"PlayerB{i+1}", team="TeamB",
            role=role, salary=9.0, is_overseas=(i < 2),
            batting_order=i + 1,
            bowling_order=(i - 7) if role in (Role.BOWL, Role.AR) else None,
        ))
    return players


@pytest.fixture
def players():
    return _make_players()


@pytest.fixture
def mu_cov(players):
    rng = np.random.default_rng(42)
    n = len(players)
    mu = rng.uniform(20, 60, size=n)
    # Random PSD covariance
    A = rng.standard_normal((n, n))
    cov = A @ A.T / n + np.eye(n) * 5.0
    return mu, cov


def test_basic_lineup_has_11_players(players, mu_cov):
    mu, cov = mu_cov
    results = optimize_lineup(players, mu, cov, contest="h2h", n_lineups=1)
    assert len(results) == 1
    assert len(results[0].players) == TEAM_SIZE


def test_salary_cap_respected(players, mu_cov):
    mu, cov = mu_cov
    result = optimize_lineup(players, mu, cov)[0]
    total_salary = sum(p.salary for p in result.players)
    from config.settings import SALARY_BUDGET
    assert total_salary <= SALARY_BUDGET + 1e-6


def test_role_constraints_satisfied(players, mu_cov):
    mu, cov = mu_cov
    result = optimize_lineup(players, mu, cov)[0]
    role_counts = {}
    for p in result.players:
        role_counts[p.role.value] = role_counts.get(p.role.value, 0) + 1
    for role, (mn, mx) in ROLE_LIMITS.items():
        count = role_counts.get(role, 0)
        assert mn <= count <= mx, f"Role {role}: got {count}, expected [{mn},{mx}]"


def test_captain_and_vc_in_lineup(players, mu_cov):
    mu, cov = mu_cov
    result = optimize_lineup(players, mu, cov)[0]
    player_ids = {p.id for p in result.players}
    assert result.captain.id in player_ids
    assert result.vice_captain.id in player_ids
    assert result.captain.id != result.vice_captain.id


def test_overseas_limit(players, mu_cov):
    mu, cov = mu_cov
    result = optimize_lineup(players, mu, cov)[0]
    overseas_count = sum(1 for p in result.players if p.is_overseas)
    assert overseas_count <= 4


def test_multiple_lineups_are_distinct(players, mu_cov):
    mu, cov = mu_cov
    results = optimize_lineup(players, mu, cov, n_lineups=3)
    assert len(results) >= 2
    lineup_sets = [frozenset(p.id for p in r.players) for r in results]
    # All lineups should be different
    assert len(set(lineup_sets)) == len(lineup_sets)


def test_gl_vs_h2h_different_lambda(players, mu_cov):
    mu, cov = mu_cov
    h2h = optimize_lineup(players, mu, cov, contest="h2h")[0]
    gl = optimize_lineup(players, mu, cov, contest="gl")[0]
    # Both should return valid lineups
    assert len(h2h.players) == TEAM_SIZE
    assert len(gl.players) == TEAM_SIZE
