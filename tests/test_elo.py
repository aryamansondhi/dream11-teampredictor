"""Tests for the ELO rating system."""
import pytest

from src.data.elo import ELOSystem, DEFAULT_ELO, _expected, _k_factor


def test_k_factor_decays():
    k0 = _k_factor(0)
    k50 = _k_factor(50)
    k200 = _k_factor(200)
    assert k0 > k50 > k200
    assert k200 > 7.0  # never below K_MIN


def test_expected_symmetric():
    assert _expected(1000, 1000) == pytest.approx(0.5)
    assert _expected(1200, 800) > 0.9


def test_elo_update_batter_wins():
    system = ELOSystem()
    # Batter hits a 4 — batter wins (runs ≥ 2)
    system.update_delivery("bat1", "bow1", "pace", "RHB", batter_runs=4, is_wicket=False)
    bat_elo = system.get("bat1").bat_vs_pace
    bow_elo = system.get("bow1").bowl_vs_rhb
    assert bat_elo > DEFAULT_ELO
    assert bow_elo < DEFAULT_ELO


def test_elo_update_wicket():
    system = ELOSystem()
    system.update_delivery("bat1", "bow1", "spin", "LHB", batter_runs=0, is_wicket=True)
    assert system.get("bat1").bat_vs_spin < DEFAULT_ELO
    assert system.get("bow1").bowl_vs_lhb > DEFAULT_ELO


def test_elo_update_dot_ball():
    system = ELOSystem()
    system.update_delivery("bat1", "bow1", "pace", "RHB", batter_runs=0, is_wicket=False)
    bat_elo = system.get("bat1").bat_vs_pace
    bow_elo = system.get("bow1").bowl_vs_rhb
    # Dot → 0.5 score for both → small changes
    assert abs(bat_elo - DEFAULT_ELO) < 10
    assert abs(bow_elo - DEFAULT_ELO) < 10


def test_multiple_updates_converge():
    """After many deliveries, the better batter should have higher ELO."""
    system = ELOSystem()
    # batter1 always scores 4; batter2 always gets out
    for _ in range(30):
        system.update_delivery("good_bat", "bow1", "pace", "RHB", batter_runs=4, is_wicket=False)
        system.update_delivery("poor_bat", "bow1", "pace", "RHB", batter_runs=0, is_wicket=True)
    assert system.get("good_bat").bat_vs_pace > system.get("poor_bat").bat_vs_pace
