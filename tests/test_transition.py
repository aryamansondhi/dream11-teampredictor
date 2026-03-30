"""Tests for the transition matrix and matchup probability calculations."""
import numpy as np
import pytest

from src.simulation.transition import (
    build_phase_priors,
    matchup_probabilities,
    elo_batter_modifier,
    elo_bowler_modifier,
    N_OUTCOMES,
    OUTCOME_IDX,
)
from src.data.models import Phase


def test_phase_priors_sum_to_one():
    priors = build_phase_priors()
    for phase, vec in priors.items():
        assert abs(vec.sum() - 1.0) < 1e-9, f"Phase {phase} doesn't sum to 1"


def test_phase_priors_with_custom_matrix():
    custom = {
        "powerplay": {"0": 0.40, "1": 0.35, "2": 0.05, "3": 0.0, "4": 0.10, "6": 0.05, "W": 0.05},
    }
    priors = build_phase_priors(custom)
    assert abs(priors["powerplay"].sum() - 1.0) < 1e-9


def test_batter_modifier_above_average_increases_boundaries():
    mods = elo_batter_modifier(1200.0)
    assert mods[OUTCOME_IDX["4"]] > 1.0
    assert mods[OUTCOME_IDX["6"]] > 1.0
    assert mods[OUTCOME_IDX["W"]] < 1.0


def test_batter_modifier_below_average_decreases_boundaries():
    mods = elo_batter_modifier(800.0)
    assert mods[OUTCOME_IDX["4"]] < 1.0
    assert mods[OUTCOME_IDX["6"]] < 1.0


def test_bowler_modifier_strong_increases_wickets():
    mods = elo_bowler_modifier(1200.0)
    assert mods[OUTCOME_IDX["W"]] > 1.0
    assert mods[OUTCOME_IDX["4"]] < 1.0


def test_matchup_probabilities_normalised():
    priors = build_phase_priors()
    probs = matchup_probabilities(
        phase=Phase.POWERPLAY,
        bat_elo=1100.0,
        bowl_elo=950.0,
        phase_priors=priors,
    )
    assert probs.shape == (N_OUTCOMES,)
    assert abs(probs.sum() - 1.0) < 1e-9
    assert (probs >= 0).all()


def test_matchup_probabilities_all_phases():
    priors = build_phase_priors()
    for phase in Phase:
        probs = matchup_probabilities(phase, 1000.0, 1000.0, priors)
        assert abs(probs.sum() - 1.0) < 1e-9
