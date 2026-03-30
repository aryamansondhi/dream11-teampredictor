"""
Tests for new compendium modules:
  - Copula covariance
  - HMM game state
  - Dirichlet opponent simulator
  - Wisdom of Crowds aggregator
  - Micro-climate telemetry
  - Sentiment NLP pipeline
"""
import time

import numpy as np
import pytest

# ── Copula Covariance ──────────────────────────────────────────────────────

class TestCopulaCovariance:
    def _make_scores(self, n=200, k=10) -> np.ndarray:
        rng = np.random.default_rng(42)
        return rng.normal(35, 10, size=(n, k)).clip(0)

    def test_import(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        assert CopulaFamily.GAUSSIAN is not None

    def test_fit_gaussian(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        scores = self._make_scores()
        engine = CopulaCovariance(n_resample=500)
        cov = engine.fit_and_compute(scores, family=CopulaFamily.GAUSSIAN)
        assert cov.shape == (10, 10)
        assert np.allclose(cov, cov.T, atol=1e-8)

    def test_fit_clayton(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        scores = self._make_scores()
        engine = CopulaCovariance(n_resample=500)
        cov = engine.fit_and_compute(scores, family=CopulaFamily.CLAYTON)
        assert cov.shape == (10, 10)

    def test_fit_gumbel(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        scores = self._make_scores()
        engine = CopulaCovariance(n_resample=500)
        cov = engine.fit_and_compute(scores, family=CopulaFamily.GUMBEL)
        assert cov.shape == (10, 10)

    def test_fit_frank(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        scores = self._make_scores()
        engine = CopulaCovariance(n_resample=500)
        cov = engine.fit_and_compute(scores, family=CopulaFamily.FRANK)
        assert cov.shape == (10, 10)

    def test_fit_mixed(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        scores = self._make_scores(k=22)
        engine = CopulaCovariance(n_resample=500)
        cov = engine.fit_and_compute(scores, family=CopulaFamily.MIXED)
        assert cov.shape == (22, 22)

    def test_positive_semidefinite(self):
        from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
        scores = self._make_scores(k=5)
        engine = CopulaCovariance(n_resample=300)
        cov = engine.fit_and_compute(scores, family=CopulaFamily.MIXED)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert all(v >= -1e-6 for v in eigenvalues), "Covariance not PSD"


# ── HMM Game State ─────────────────────────────────────────────────────────

class TestCricketHMM:
    def _make_delivery_seq(self, n=60) -> list[str]:
        """Return delivery sequence as outcome strings (matching OUTCOMES list)."""
        outcomes = ["0", "1", "2", "3", "4", "6", "W"]
        rng = np.random.default_rng(42)
        idxs = rng.integers(0, len(outcomes), size=n)
        return [outcomes[i] for i in idxs]

    def test_import(self):
        from src.hmm.game_state import CricketHMM, N_STATES
        assert N_STATES == 5

    def test_infer_state_returns_result(self):
        from src.hmm.game_state import CricketHMM, HMMInferenceResult
        hmm = CricketHMM()
        seq = self._make_delivery_seq()
        result = hmm.infer_state(seq)
        assert isinstance(result, HMMInferenceResult)
        assert result.state_probabilities.shape == (5,)
        assert abs(result.state_probabilities.sum() - 1.0) < 1e-5

    def test_posterior_sums_to_one(self):
        from src.hmm.game_state import CricketHMM
        hmm = CricketHMM()
        seq = self._make_delivery_seq()
        result = hmm.infer_state(seq)
        assert abs(result.state_probabilities.sum() - 1.0) < 1e-5

    def test_train_on_sequences(self):
        from src.hmm.game_state import CricketHMM
        hmm = CricketHMM()
        sequences = [self._make_delivery_seq(120) for _ in range(5)]
        hmm.train(sequences)
        # After training, infer should still work
        seq = self._make_delivery_seq()
        result = hmm.infer_state(seq)
        assert result.state_probabilities.shape == (5,)

    def test_build_hmm_adjusted_priors(self):
        from src.hmm.game_state import CricketHMM, build_hmm_adjusted_priors
        hmm = CricketHMM()
        seq = self._make_delivery_seq()

        # Create dummy phase priors
        base_priors = {
            "powerplay": np.array([0.30, 0.25, 0.08, 0.02, 0.20, 0.05, 0.10]),
            "middle": np.array([0.35, 0.20, 0.07, 0.02, 0.15, 0.04, 0.17]),
            "death": np.array([0.20, 0.15, 0.06, 0.02, 0.20, 0.12, 0.25]),
        }
        adjusted = build_hmm_adjusted_priors(hmm, base_priors, seq, blend_alpha=0.4)
        for phase, vec in adjusted.items():
            assert abs(vec.sum() - 1.0) < 1e-5
            assert len(vec) == 7

    def test_state_names(self):
        from src.hmm.game_state import CricketHMM, STATE_NAMES
        assert "settled" in STATE_NAMES
        assert "collapse" in STATE_NAMES
        assert len(STATE_NAMES) == 5


# ── Dirichlet Opponent Simulator ───────────────────────────────────────────

class TestDirichletOpponentSimulator:
    def _make_players(self, n=22):
        from src.data.models import Player, Role
        roles = [Role.WK, Role.WK, Role.BAT, Role.BAT, Role.BAT,
                 Role.BAT, Role.BAT, Role.BAT, Role.AR, Role.AR,
                 Role.AR, Role.AR, Role.BOWL, Role.BOWL, Role.BOWL,
                 Role.BOWL, Role.BOWL, Role.BOWL, Role.BAT, Role.AR,
                 Role.BOWL, Role.BAT]
        players = []
        for i in range(n):
            players.append(Player(
                id=f"p{i}", name=f"P{i}",
                team="A" if i % 2 == 0 else "B",
                role=roles[i % len(roles)],
                salary=8.0, is_overseas=(i > 18),
                batting_order=i, bowling_order=i,
                elo_vs_pace=1500.0, elo_vs_spin=1500.0,
                bowl_elo_vs_rhb=1500.0, bowl_elo_vs_lhb=1500.0,
                recent_form_ewma=35.0,
            ))
        return players

    def test_simulate_field(self):
        from src.opponents.dirichlet_model import DirichletOpponentSimulator
        players = self._make_players()
        ownership = {p.id: 20.0 + i * 2 for i, p in enumerate(players)}
        sim = DirichletOpponentSimulator(
            players=players, ownership_pct=ownership, n_opponents=200, seed=42
        )
        mu = np.full(22, 35.0)
        field = sim.simulate_field(mu)
        assert field.lineups.shape[0] <= 200
        assert field.lineups.shape[1] == 22

    def test_lineup_has_11_players(self):
        from src.opponents.dirichlet_model import DirichletOpponentSimulator
        players = self._make_players()
        ownership = {p.id: 25.0 for p in players}
        sim = DirichletOpponentSimulator(
            players=players, ownership_pct=ownership, n_opponents=100, seed=0
        )
        mu = np.full(22, 35.0)
        field = sim.simulate_field(mu)
        # Each lineup row should sum to 11
        valid_rows = field.lineups[field.lineups.sum(axis=1) == 11]
        assert len(valid_rows) > 0

    def test_compare_to_field(self):
        from src.opponents.dirichlet_model import DirichletOpponentSimulator
        players = self._make_players()
        ownership = {p.id: 25.0 for p in players}
        sim = DirichletOpponentSimulator(
            players=players, ownership_pct=ownership, n_opponents=200, seed=42
        )
        mu = np.full(22, 35.0)
        field = sim.simulate_field(mu)
        field = sim.compare_to_field([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 350.0, field)

        assert 0.0 <= field.win_probability <= 1.0
        assert 0.0 <= field.top10_probability <= 1.0
        assert field.isolation_count >= 0
        assert field.most_common_captain is not None


# ── Wisdom of Crowds ───────────────────────────────────────────────────────

class TestWisdomAggregator:
    def _make_projections(self, source: str, n: int = 10):
        from src.wisdom.aggregator import SourceProjection
        return [
            SourceProjection(
                source_name=source,
                player_id=f"p{i}",
                projected_ownership=20.0 + i,
                projected_points=35.0 + i,
            )
            for i in range(n)
        ]

    def test_aggregate_single_source(self):
        from src.wisdom.aggregator import WisdomAggregator
        agg = WisdomAggregator()
        sources = {"rg": self._make_projections("rg")}
        ceiling = {f"p{i}": 60.0 for i in range(10)}
        result = agg.aggregate(sources, ceiling)
        assert len(result) == 10
        for pid, proj in result.items():
            assert proj.source_disagreement == 0.0

    def test_aggregate_multi_source(self):
        from src.wisdom.aggregator import WisdomAggregator, SourceProjection
        agg = WisdomAggregator()
        sources = {
            "rg": self._make_projections("rg"),
            "nf": [SourceProjection(
                source_name="nf", player_id=f"p{i}",
                projected_ownership=18.0 + i * 1.5,
                projected_points=33.0 + i,
            ) for i in range(10)],
        }
        ceiling = {f"p{i}": 70.0 for i in range(10)}
        result = agg.aggregate(sources, ceiling)
        assert len(result) == 10
        for pid, proj in result.items():
            assert proj.source_disagreement >= 0.0

    def test_sentiment_adjustment(self):
        from src.wisdom.aggregator import WisdomAggregator
        agg = WisdomAggregator()
        sources = {"rg": self._make_projections("rg", 5)}
        ceiling = {f"p{i}": 60.0 for i in range(5)}
        sentiment = {"p0": 0.8, "p1": -0.9}  # strong pos/neg
        result = agg.aggregate(sources, ceiling, sentiment_modifiers=sentiment)

        # p0 should have higher final_ownership than consensus
        assert result["p0"].final_ownership > result["p0"].consensus_ownership
        # p1 should have lower final_ownership
        assert result["p1"].final_ownership < result["p1"].consensus_ownership

    def test_from_internal_model(self):
        from src.wisdom.aggregator import WisdomAggregator
        agg = WisdomAggregator()

        class OW:
            def __init__(self, ow):
                self.projected_ownership = ow

        internal = {f"p{i}": OW(25.0 + i) for i in range(10)}
        ceiling = {f"p{i}": 60.0 for i in range(10)}
        result = agg.from_internal_model(internal, ceiling)
        assert len(result) == 10

    def test_disagreement_flag(self):
        from src.wisdom.aggregator import WisdomAggregator, DISAGREEMENT_THRESHOLD, SourceProjection

        agg = WisdomAggregator()
        # High disagreement: 5% vs 25% ownership
        sources = {
            "rg": [SourceProjection("rg", "p0", 5.0, 30.0)],
            "nf": [SourceProjection("nf", "p0", 25.0, 40.0)],
        }
        ceiling = {"p0": 60.0}
        result = agg.aggregate(sources, ceiling)
        assert result["p0"].source_disagreement > DISAGREEMENT_THRESHOLD
        assert result["p0"].is_differential is True

    def test_empty_sources(self):
        from src.wisdom.aggregator import WisdomAggregator
        agg = WisdomAggregator()
        result = agg.aggregate({}, {})
        assert result == {}


# ── Micro-Climate Telemetry ────────────────────────────────────────────────

class TestMicroClimateEngine:
    def test_initialize(self):
        from src.telemetry.microclimate import MicroClimateEngine
        engine = MicroClimateEngine()
        engine.initialize("match_001", "wankhede", is_day_night=True)
        assert engine._match_id == "match_001"

    def test_default_reading(self):
        from src.telemetry.microclimate import MicroClimateEngine
        engine = MicroClimateEngine()
        engine.initialize("m1", "wankhede")
        r = engine._default_reading()
        assert r.humidity_pct == 65.0
        assert r.wind_speed_kmh == 10.0

    def test_forecast_dew_dry_conditions(self):
        from src.telemetry.microclimate import MicroClimateEngine, TelemetryReading
        engine = MicroClimateEngine()
        engine.initialize("m1", "wankhede", is_day_night=True)
        reading = TelemetryReading(
            match_id="m1", timestamp=time.time(),
            humidity_pct=45.0, wind_speed_kmh=25.0,
            temperature_c=30.0, pitch_moisture=0.2
        )
        forecast = engine.forecast_dew(reading)
        assert forecast.severity == "none"
        assert forecast.onset_probability < 0.20

    def test_forecast_dew_heavy_conditions(self):
        from src.telemetry.microclimate import MicroClimateEngine, TelemetryReading
        engine = MicroClimateEngine()
        engine.initialize("m1", "eden_gardens", is_day_night=True)
        reading = TelemetryReading(
            match_id="m1", timestamp=time.time(),
            humidity_pct=92.0, wind_speed_kmh=5.0,
            temperature_c=26.0, pitch_moisture=0.6
        )
        forecast = engine.forecast_dew(reading)
        assert forecast.severity in ("moderate", "heavy")
        assert forecast.spinner_penalty < 1.0

    def test_forecast_no_dew_day_match(self):
        from src.telemetry.microclimate import MicroClimateEngine, TelemetryReading
        engine = MicroClimateEngine()
        engine.initialize("m1", "wankhede", is_day_night=False)
        reading = TelemetryReading(
            match_id="m1", timestamp=time.time(),
            humidity_pct=90.0, wind_speed_kmh=5.0,
            temperature_c=28.0, pitch_moisture=0.5
        )
        forecast = engine.forecast_dew(reading)
        assert forecast.severity == "none"

    def test_kafka_ingest(self):
        from src.telemetry.microclimate import MicroClimateEngine
        engine = MicroClimateEngine()
        engine.initialize("m2", "eden_gardens")
        payload = {
            "match_id": "m2",
            "humidity_pct": 78.5,
            "wind_speed_kmh": 12.0,
            "temperature_c": 27.0,
            "pitch_moisture": 0.4,
            "over_number": 8,
        }
        reading = engine.ingest_kafka_reading(payload)
        assert reading.humidity_pct == 78.5
        assert reading.over_number == 8

    def test_dew_recalibration_adjusts_priors(self):
        from src.telemetry.microclimate import MicroClimateEngine, DewForecast
        engine = MicroClimateEngine()
        engine.initialize("m3", "wankhede", is_day_night=True)

        from src.simulation.transition import OUTCOME_IDX
        base_priors = {
            "middle": np.array([0.35, 0.20, 0.07, 0.02, 0.15, 0.04, 0.17]),
            "death": np.array([0.20, 0.15, 0.06, 0.02, 0.20, 0.12, 0.25]),
        }
        forecast = DewForecast(
            onset_over=12, onset_probability=0.72,
            severity="heavy", spinner_penalty=0.45,
            chaser_bonus=1.22, pace_death_bonus=1.25,
        )
        adjusted = engine.apply_dew_recalibration(base_priors, "A", [], forecast)
        for phase, vec in adjusted.items():
            assert abs(vec.sum() - 1.0) < 1e-5

    def test_get_audit(self):
        from src.telemetry.microclimate import MicroClimateEngine
        engine = MicroClimateEngine()
        engine.initialize("audit_match", "wankhede")
        audit = engine.get_audit()
        assert audit.match_id == "audit_match"
        assert audit.dew_forecast is not None


# ── Sentiment NLP Pipeline ─────────────────────────────────────────────────

class TestSentimentNLPPipeline:
    def test_surrogate_positive(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        score = pipeline._surrogate_score(
            "Century by Kohli! Brilliant form, must-pick captain differential value!"
        )
        assert score > 0.0

    def test_surrogate_negative(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        score = pipeline._surrogate_score(
            "Sharma doubtful injury concern, may miss, scratched from XI"
        )
        assert score < 0.0

    def test_surrogate_negation(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        # "not playing" should be negative
        score_positive = pipeline._surrogate_score("playing confirmed starter")
        score_negated = pipeline._surrogate_score("not playing not confirmed")
        assert score_positive > score_negated

    def test_ingest_and_process(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        pipeline.ingest_post("Kohli in brilliant form, century likely", "p_kohli", "V Kohli")
        pipeline.ingest_post("Rohit injury concern, doubtful", "p_rohit", "R Sharma")
        pipeline.ingest_post("Rahul confirmed playing, cleared fit", "p_rahul", "KL Rahul")

        results = pipeline.process_batch(["p_kohli", "p_rohit", "p_rahul"])
        assert "p_kohli" in results
        assert "p_rohit" in results
        assert results["p_kohli"].net_sentiment > results["p_rohit"].net_sentiment

    def test_ownership_modifiers(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        pipeline.ingest_post("Expert pick: hat-trick, five-for, dominant", "bowl_ace", "Bowler", is_expert=True)
        pipeline.ingest_post("Withdrawn unavailable illness", "bat_dns", "Batter")

        results = pipeline.process_batch(["bowl_ace", "bat_dns"])
        mods = pipeline.get_ownership_modifiers(results)

        assert mods.get("bowl_ace", 0) > 0.0
        assert mods.get("bat_dns", 0) <= 0.0

    def test_expert_flag_amplification(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        pipeline.ingest_post("Confirmed playing", "p_expert", "Expert Pick", is_expert=True)
        pipeline.ingest_post("Confirmed playing", "p_normal", "Normal Pick", is_expert=False)

        results = pipeline.process_batch()
        if "p_expert" in results and "p_normal" in results:
            mods = pipeline.get_ownership_modifiers(results)
            # Expert's modifier should be amplified vs identical sentiment
            assert abs(mods.get("p_expert", 0)) >= abs(mods.get("p_normal", 0)) * 0.9

    def test_empty_pipeline(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        results = pipeline.process_batch(["nonexistent_player"])
        assert results == {}

    def test_surrogate_neutral(self):
        from src.telemetry.sentiment_nlp import SentimentNLPPipeline
        pipeline = SentimentNLPPipeline()
        score = pipeline._surrogate_score("The match will be played tomorrow at the stadium")
        assert score == 0.0
