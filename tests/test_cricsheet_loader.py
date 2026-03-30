"""Tests for Cricsheet loader and fantasy score aggregation."""
import pandas as pd
import pytest

from src.data.cricsheet_loader import (
    _extract_deliveries,
    build_player_fantasy_records,
    compute_transition_matrix,
    _default_transition_matrix,
)


SAMPLE_MATCH = {
    "innings": [
        {
            "team": "TeamA",
            "overs": [
                {
                    "over": 0,
                    "deliveries": [
                        {"batter": "P1", "bowler": "P6", "runs": {"batter": 4, "extras": 0, "total": 4}},
                        {"batter": "P1", "bowler": "P6", "runs": {"batter": 6, "extras": 0, "total": 6}},
                        {"batter": "P1", "bowler": "P6", "runs": {"batter": 1, "extras": 0, "total": 1}},
                        {"batter": "P2", "bowler": "P6", "runs": {"batter": 0, "extras": 0, "total": 0},
                         "wickets": [{"kind": "bowled", "player_out": "P2"}]},
                        {"batter": "P3", "bowler": "P6", "runs": {"batter": 2, "extras": 0, "total": 2}},
                        {"batter": "P1", "bowler": "P6", "runs": {"batter": 0, "extras": 0, "total": 0}},
                    ],
                }
            ],
        }
    ]
}


def test_extract_deliveries_count():
    deliveries = _extract_deliveries(SAMPLE_MATCH)
    assert len(deliveries) == 6


def test_extract_deliveries_wicket():
    deliveries = _extract_deliveries(SAMPLE_MATCH)
    wickets = [d for d in deliveries if d["is_wicket"]]
    assert len(wickets) == 1
    assert wickets[0]["how_out"] == "bowled"


def test_extract_deliveries_boundaries():
    deliveries = _extract_deliveries(SAMPLE_MATCH)
    fours = [d for d in deliveries if d["is_boundary_4"]]
    sixes = [d for d in deliveries if d["is_boundary_6"]]
    assert len(fours) == 1
    assert len(sixes) == 1


def test_build_player_fantasy_records():
    deliveries = pd.DataFrame(_extract_deliveries(SAMPLE_MATCH))
    deliveries["match_id"] = "test_match"
    records = build_player_fantasy_records(deliveries)
    assert not records.empty
    p1_score = records[records["player"] == "P1"]["fantasy_score"].values[0]
    # P1: 4+6+1+0 = 11 runs + 1 four bonus + 2 six bonus = 14
    assert p1_score == pytest.approx(14.0, abs=1.0)


def test_compute_transition_matrix():
    deliveries = pd.DataFrame(_extract_deliveries(SAMPLE_MATCH))
    deliveries["match_id"] = "test_match"
    matrix = compute_transition_matrix(deliveries)
    assert "powerplay" in matrix
    total = sum(matrix["powerplay"].values())
    assert abs(total - 1.0) < 1e-9


def test_default_transition_matrix_normalised():
    matrix = _default_transition_matrix()
    for phase, probs in matrix.items():
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-9, f"Phase {phase} probs don't sum to 1"
