"""Tests for the feature store (in-memory fallback, no Redis required)."""
import pytest

from src.data.elo import PlayerELO
from src.data.feature_store import FeatureStore
from src.data.models import VenuePrior, Phase


@pytest.fixture
def fs():
    """FeatureStore in in-memory fallback mode (no Redis)."""
    store = FeatureStore(host="localhost", port=9999)  # intentionally wrong port
    return store


def test_elo_roundtrip(fs):
    elo = PlayerELO(
        player_id="p1",
        bat_vs_pace=1150.0,
        bat_vs_spin=980.0,
        bowl_vs_rhb=1050.0,
        bowl_vs_lhb=1020.0,
    )
    fs.save_elo(elo)
    loaded = fs.load_elo("p1")
    assert loaded.bat_vs_pace == pytest.approx(1150.0)
    assert loaded.bat_vs_spin == pytest.approx(980.0)


def test_elo_default_for_unknown_player(fs):
    elo = fs.load_elo("unknown_player")
    assert elo.bat_vs_pace == 1000.0


def test_venue_prior_roundtrip(fs):
    prior = VenuePrior(
        venue_id="wankhede",
        avg_first_innings_score=175.0,
        pace_wicket_pct=0.60,
    )
    fs.save_venue_prior(prior)
    loaded = fs.load_venue_prior("wankhede")
    assert loaded.avg_first_innings_score == pytest.approx(175.0)
    assert loaded.pace_wicket_pct == pytest.approx(0.60)


def test_venue_prior_default_for_unknown(fs):
    prior = fs.load_venue_prior("nonexistent_venue")
    assert prior.venue_id == "nonexistent_venue"
    assert prior.avg_first_innings_score > 0


def test_ewma_no_history(fs):
    ewma = fs.get_ewma("new_player")
    assert ewma == 0.0


def test_ewma_with_history(fs):
    for score in [30.0, 45.0, 20.0, 55.0, 40.0]:
        fs.record_fantasy_score("p2", score)
    ewma = fs.get_ewma("p2")
    assert 20.0 < ewma < 60.0


def test_transition_matrix_roundtrip(fs):
    matrix = {
        "powerplay": {"0": 0.35, "1": 0.30, "2": 0.08, "3": 0.01, "4": 0.14, "6": 0.06, "W": 0.06},
    }
    fs.save_transition_matrix("test_venue", matrix)
    loaded = fs.load_transition_matrix("test_venue")
    assert loaded is not None
    assert loaded["powerplay"]["0"] == pytest.approx(0.35)


def test_transition_matrix_none_for_unknown(fs):
    result = fs.load_transition_matrix("unknown_venue")
    assert result is None
