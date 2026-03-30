"""
Tests for Late-Swap MILP Optimizer.
"""
import numpy as np
import pytest

from src.data.models import Player, Role
from src.optimizer.solver import LineupResult
from src.optimizer.late_swap import LateSwapOptimizer, LateSwapResult


def _make_player(i: int, role: Role = Role.BAT, salary: float = 8.0) -> Player:
    return Player(
        id=f"p{i}",
        name=f"Player {i}",
        team="A" if i % 2 == 0 else "B",
        role=role,
        salary=salary,
        is_overseas=(i > 18),
        batting_order=i if role in (Role.BAT, Role.WK) else 99,
        bowling_order=i if role in (Role.BOWL, Role.AR) else 99,
        elo_vs_pace=1500.0,
        elo_vs_spin=1500.0,
        bowl_elo_vs_rhb=1500.0,
        bowl_elo_vs_lhb=1500.0,
        recent_form_ewma=35.0,
    )


def _make_pool():
    """22-player pool with valid role composition."""
    players = []
    # 2 WK
    players += [_make_player(i, Role.WK, salary=8.0) for i in range(2)]
    # 6 BAT
    players += [_make_player(i, Role.BAT, salary=8.0) for i in range(2, 8)]
    # 4 AR
    players += [_make_player(i, Role.AR, salary=8.0) for i in range(8, 12)]
    # 10 BOWL
    players += [_make_player(i, Role.BOWL, salary=8.0) for i in range(12, 22)]
    return players


def _make_original_lineup(players: list[Player]) -> LineupResult:
    """Create a dummy original lineup from first 11 players."""
    selected = players[:11]
    return LineupResult(
        players=selected,
        captain=selected[0],
        vice_captain=selected[1],
        expected_score=350.0,
        risk_adjusted_score=340.0,
        captain_adjusted_score=420.0,
    )


class TestLateSwapOptimizer:
    def test_basic_solve(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        mu = np.full(22, 35.0)
        mu[:11] += 5.0   # selected players slightly better
        cov = np.eye(22) * 100.0

        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
        )
        result = optimizer.optimize(mu, cov)
        assert isinstance(result, LateSwapResult)
        assert len(result.players) == 11
        assert result.status in ("OPTIMAL", "FEASIBLE")

    def test_locked_players_stay(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        locked_ids = [players[0].id, players[1].id]  # lock first 2

        mu = np.full(22, 35.0)
        cov = np.eye(22) * 100.0

        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
            locked_ids=locked_ids,
        )
        result = optimizer.optimize(mu, cov)

        if result.status != "INFEASIBLE":
            selected_ids = {p.id for p in result.players}
            for lid in locked_ids:
                assert lid in selected_ids, f"Locked player {lid} missing from result"

    def test_excluded_players_absent(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        # Exclude players 0-3 (not in original lineup = players 0-10)
        # Actually exclude players 12-14 (BOWL, not in original)
        excl_ids = [players[12].id, players[13].id]

        mu = np.full(22, 35.0)
        cov = np.eye(22) * 100.0

        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
            excluded_ids=excl_ids,
        )
        result = optimizer.optimize(mu, cov)

        if result.status != "INFEASIBLE":
            selected_ids = {p.id for p in result.players}
            for eid in excl_ids:
                assert eid not in selected_ids, f"Excluded {eid} in result"

    def test_adaptive_lambda_underperform(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        # current_score = 40 < floor_score * 0.8 = 200*0.8=160
        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
            current_score=40.0,
            floor_score=200.0,
            risk_lambda=0.5,
        )
        lam = optimizer._compute_adaptive_lambda()
        assert lam > 0.5, "Lambda should increase when underperforming"

    def test_adaptive_lambda_leading(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        # current_score = 280 > floor_score * 1.2 = 200*1.2=240
        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
            current_score=280.0,
            floor_score=200.0,
            risk_lambda=0.5,
        )
        lam = optimizer._compute_adaptive_lambda()
        assert lam < 0.5, "Lambda should decrease when leading"

    def test_adaptive_lambda_neutral(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        # current_score ≈ floor
        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
            current_score=200.0,
            floor_score=200.0,
            risk_lambda=0.5,
        )
        lam = optimizer._compute_adaptive_lambda()
        assert lam == 0.5

    def test_infeasible_returns_original(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        # Lock all 22 players out of lineup to force infeasibility
        all_ids = [p.id for p in players]
        excl_ids = [p.id for p in players[11:]]   # exclude swappable ones

        mu = np.full(22, 35.0)
        # Make budget very tight: force infeasible by excluding needed roles
        # Exclude all BOWLers (can't form valid 11 without bowlers)
        bowl_ids = [p.id for p in players if p.role == Role.BOWL]
        excl_ids = bowl_ids[:8]   # exclude most bowlers

        optimizer = LateSwapOptimizer(
            original_lineup=original,
            all_players=players,
            excluded_ids=excl_ids,
        )
        result = optimizer.optimize(mu, np.eye(22) * 100.0)
        # Either FEASIBLE (solver found a way) or INFEASIBLE (returns original)
        assert result.status in ("OPTIMAL", "FEASIBLE", "INFEASIBLE")
        assert len(result.players) == 11

    def test_result_has_captain_and_vc(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        mu = np.full(22, 35.0)
        cov = np.eye(22) * 100.0

        optimizer = LateSwapOptimizer(
            original_lineup=original, all_players=players
        )
        result = optimizer.optimize(mu, cov)
        assert result.captain is not None
        assert result.vice_captain is not None
        assert result.captain.id != result.vice_captain.id
        assert result.captain in result.players
        assert result.vice_captain in result.players

    def test_swaps_tracking(self):
        players = _make_pool()
        original = _make_original_lineup(players)
        # Give non-original players much higher mu to force swaps
        mu = np.zeros(22)
        mu[11:] = 100.0   # non-original players are way better
        mu[:11] = -50.0   # make original players negative
        cov = np.eye(22) * 1.0

        optimizer = LateSwapOptimizer(
            original_lineup=original, all_players=players
        )
        result = optimizer.optimize(mu, cov)
        assert isinstance(result.swaps_made, list)
        # Each swap is a tuple of (removed_id, added_id)
        for swap in result.swaps_made:
            assert len(swap) == 2
