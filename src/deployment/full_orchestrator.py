"""
Full Orchestrator (v3) — integrates all compendium modules.

Pipeline (30-minute toss-to-first-ball window):
  1.  Parse webhook → MatchContext
  2.  Enrich players (ELO, EWMA) from FeatureStore
  3.  [Telemetry] Poll micro-climate; forecast dew; recalibrate transitions
  4.  [HMM] Infer game state; build HMM-adjusted phase priors
  5.  Detect game scripts (venue-aware)
  6.  For each game script: run Monte Carlo with script+HMM-modified transitions
  7.  Compute composite mu (probability-weighted across scripts)
  8.  Apply opportunity layer:
        - Impact player adjustments (XGBoost)
        - Fielding bonus
        - Venue context (dew, boundary, toss)
        - Overs allocation (death multiplier for bowlers)
  9.  [Copula] Compute copula-based covariance (preserves tail dependence)
  10. Compute percentiles
  11. [Sentiment] Process social posts → ownership modifiers
  12. [Wisdom] Aggregate multi-source ownership consensus
  13. [Dirichlet] Simulate opponent field; compute win/top10 probabilities
  14. Apply late news / DNP flags
  15. Run contest optimizer (H2H cash + GPP multi-entry with ownership cap)
  16. Generate explainability reason codes
  17. Persist results (Redis + optional PostgreSQL)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config.settings import MONTE_CARLO_ITERATIONS
from src.context.game_scripts import build_game_scripts, apply_script_modifier, composite_mu_across_scripts
from src.context.late_news import LateNewsProcessor
from src.context.venue_context import VenueContextModel, apply_venue_adjustments
from src.data.feature_store import FeatureStore
from src.data.live_api import parse_webhook_payload
from src.data.models import MatchContext
from src.explainability.backtesting import Backtester
from src.explainability.percentiles import compute_percentiles, percentile_arrays
from src.explainability.reason_codes import ExplainabilityLogger
from src.game_theory.contest_optimizer import ContestOptimizer
from src.game_theory.ownership import OwnershipModel
from src.opportunity.fielding import FieldingModel, apply_fielding_bonus
from src.opportunity.impact_player import ImpactPlayerModel, apply_impact_adjustments
from src.opportunity.overs_allocation import OversAllocationEngine
from src.simulation.covariance import shrinkage_covariance, structural_covariance
from src.simulation.monte_carlo import MonteCarloSimulator
from src.optimizer.solver import LineupResult

# ── Compendium module imports (graceful degradation if not installed) ───────
try:
    from src.copula.copula_covariance import CopulaCovariance, CopulaFamily
    _COPULA_AVAILABLE = True
except ImportError:
    _COPULA_AVAILABLE = False

try:
    from src.hmm.game_state import CricketHMM, build_hmm_adjusted_priors
    _HMM_AVAILABLE = True
except ImportError:
    _HMM_AVAILABLE = False

try:
    from src.opponents.dirichlet_model import DirichletOpponentSimulator
    _DIRICHLET_AVAILABLE = True
except ImportError:
    _DIRICHLET_AVAILABLE = False

try:
    from src.wisdom.aggregator import WisdomAggregator
    _WISDOM_AVAILABLE = True
except ImportError:
    _WISDOM_AVAILABLE = False

try:
    from src.telemetry.microclimate import MicroClimateEngine
    _TELEMETRY_AVAILABLE = True
except ImportError:
    _TELEMETRY_AVAILABLE = False

try:
    from src.telemetry.sentiment_nlp import SentimentNLPPipeline
    _SENTIMENT_AVAILABLE = True
except ImportError:
    _SENTIMENT_AVAILABLE = False

log = logging.getLogger(__name__)


@dataclass
class CompendiumAugments:
    """Optional outputs from the compendium layer, for explainability."""
    dew_severity: str = "none"
    dew_onset_over: Optional[int] = None
    hmm_state: Optional[str] = None
    win_probability: float = 0.0
    top10_probability: float = 0.0
    isolation_count: int = 0
    copula_family: str = "structural"
    sentiment_modifiers: dict = field(default_factory=dict)
    wisdom_projections: dict = field(default_factory=dict)


@dataclass
class FullOrchestratorResult:
    match_id: str
    h2h_lineup: Optional[LineupResult] = None
    gl_lineups: list[LineupResult] = field(default_factory=list)
    reason_codes_h2h: list = field(default_factory=list)
    reason_codes_gl: list = field(default_factory=list)
    augments: CompendiumAugments = field(default_factory=CompendiumAugments)
    timing: dict = field(default_factory=dict)


class FullOrchestrator:
    """
    Complete production-grade orchestrator including all compendium modules.

    Parameters
    ----------
    feature_store       : Redis-backed feature store (or in-memory fallback)
    n_gl_lineups        : number of GPP lineups to generate
    n_mc_iterations     : total Monte Carlo ball simulations
    is_day_night        : for dew prediction (D/N matches only)
    use_copula          : enable Copula covariance (default True)
    use_hmm             : enable HMM game-state priors (default True)
    use_dirichlet       : enable Dirichlet opponent simulation (default True)
    use_sentiment       : enable RoBERTa/surrogate sentiment (default True)
    latitude/longitude  : venue coordinates for live weather polling
    """

    def __init__(
        self,
        feature_store: Optional[FeatureStore] = None,
        n_gl_lineups: int = 5,
        n_mc_iterations: int = MONTE_CARLO_ITERATIONS,
        is_day_night: bool = True,
        use_copula: bool = True,
        use_hmm: bool = True,
        use_dirichlet: bool = True,
        use_sentiment: bool = True,
        latitude: float = 19.0758,   # default: Mumbai (Wankhede)
        longitude: float = 72.8776,
    ) -> None:
        self.fs = feature_store or FeatureStore()
        self.n_gl_lineups = n_gl_lineups
        self.n_mc_iterations = n_mc_iterations
        self.is_day_night = is_day_night
        self.use_copula = use_copula and _COPULA_AVAILABLE
        self.use_hmm = use_hmm and _HMM_AVAILABLE
        self.use_dirichlet = use_dirichlet and _DIRICHLET_AVAILABLE
        self.use_sentiment = use_sentiment and _SENTIMENT_AVAILABLE
        self.latitude = latitude
        self.longitude = longitude

        self.late_news = LateNewsProcessor()
        self.backtester = Backtester()
        self._explainer = ExplainabilityLogger()

        # Compendium module instances
        self._climate = MicroClimateEngine(feature_store=self.fs) if _TELEMETRY_AVAILABLE else None
        self._hmm = CricketHMM() if _HMM_AVAILABLE else None
        self._sentiment = SentimentNLPPipeline(feature_store=self.fs) if _SENTIMENT_AVAILABLE else None
        self._wisdom = WisdomAggregator(feature_store=self.fs) if _WISDOM_AVAILABLE else None

    def run(self, payload: dict) -> FullOrchestratorResult:
        t0 = time.perf_counter()
        match_id = str(payload.get("match_id", "unknown"))
        log.info("[%s] FullOrchestrator v3 started", match_id)
        augments = CompendiumAugments()

        # ── 1. Parse & enrich ─────────────────────────────────────────────
        context: MatchContext = parse_webhook_payload(payload)
        self.fs.enrich_players(context.players)
        context.venue_prior = self.fs.load_venue_prior(context.venue_id)
        historical_matrix = self.fs.load_transition_matrix(context.venue_id)

        # ── 2. Micro-climate telemetry + dew recalibration ────────────────
        phase_priors_override = None
        if self._climate is not None:
            self._climate.initialize(
                match_id, context.venue_id, self.is_day_night
            )
            # Use Kafka-ingested reading if available, else default
            climate_reading = self._climate.get_latest_from_cache() or \
                              self._climate._default_reading()
            dew_forecast = self._climate.forecast_dew(climate_reading)

            augments.dew_severity = dew_forecast.severity
            augments.dew_onset_over = dew_forecast.onset_over

            if dew_forecast.severity != "none":
                from src.simulation.transition import build_phase_priors
                base_priors = build_phase_priors(historical_matrix)
                phase_priors_override = self._climate.apply_dew_recalibration(
                    base_priors, context.toss_winner,
                    context.players, dew_forecast
                )
                log.info("[%s] Dew recalibration applied: %s", match_id, dew_forecast.severity)

        # ── 3. HMM game state inference ───────────────────────────────────
        hmm_adjusted_priors = None
        if self.use_hmm and self._hmm is not None:
            # Load recent delivery sequence from feature store if available
            recent_deliveries = self._load_recent_deliveries(context.venue_id)
            if recent_deliveries:
                try:
                    state_seq, posterior = self._hmm.infer_state(recent_deliveries)
                    current_state_name = state_seq[-1] if state_seq else None
                    augments.hmm_state = current_state_name

                    from src.simulation.transition import build_phase_priors
                    base = phase_priors_override or build_phase_priors(historical_matrix)
                    hmm_adjusted_priors = build_hmm_adjusted_priors(
                        base, posterior, blend_alpha=0.4
                    )
                    log.info("[%s] HMM state: %s", match_id, current_state_name)
                except Exception as e:
                    log.warning("[%s] HMM inference failed: %s", match_id, e)

        effective_priors = hmm_adjusted_priors or phase_priors_override

        # ── 4. Game scripts × Monte Carlo ─────────────────────────────────
        t_sim = time.perf_counter()
        scripts = build_game_scripts(context.venue_prior)
        script_mus = []
        all_scores_combined = None

        for script in scripts:
            sim = MonteCarloSimulator(
                context=context,
                historical_matrix=historical_matrix,
                n_iterations=max(200, self.n_mc_iterations // len(scripts)),
            )
            from src.simulation.transition import build_phase_priors
            base = effective_priors or build_phase_priors(historical_matrix)
            sim.phase_priors = apply_script_modifier(base, script)

            result = sim.run()
            script_mus.append((script, result.mu))

            if all_scores_combined is None:
                all_scores_combined = result.all_scores
            else:
                all_scores_combined = np.vstack([all_scores_combined, result.all_scores])

        mu = composite_mu_across_scripts(script_mus)
        sim_elapsed = time.perf_counter() - t_sim
        log.info("[%s] Simulation: %.2fs", match_id, sim_elapsed)

        # ── 5. Opportunity layer ──────────────────────────────────────────
        impact_model = ImpactPlayerModel()
        # Inject climate context into impact model for XGBoost features
        if self._climate is not None and _TELEMETRY_AVAILABLE:
            humidity = climate_reading.humidity_pct if 'climate_reading' in dir() else 65.0
            impact_model.set_context(humidity_pct=humidity)
        impact_adj = impact_model.compute(context)
        mu = apply_impact_adjustments(mu, context.players, impact_adj)

        overs_engine = OversAllocationEngine()
        from src.data.models import Role
        bowlers = [p for p in context.players if p.role in (Role.BOWL, Role.AR)]
        overs_alloc = overs_engine.predict(bowlers)
        spin_overs = sum(
            a.phase_dist.get("middle", 0) for a in overs_alloc.values()
        ) * 0.45

        fielding_model = FieldingModel()
        fielding_exp = fielding_model.compute(context.players, context.venue_prior, spin_overs)
        mu = apply_fielding_bonus(mu, context.players, fielding_exp)

        venue_model = VenueContextModel(is_day_night=self.is_day_night)
        venue_adj = venue_model.compute(context)
        mu = apply_venue_adjustments(mu, context.players, venue_adj)

        # ── 6. Copula covariance ──────────────────────────────────────────
        if self.use_copula and all_scores_combined is not None:
            try:
                copula_engine = CopulaCovariance(
                    family=CopulaFamily.MIXED, n_simulations=2000
                )
                cov = copula_engine.fit_and_compute(all_scores_combined)
                augments.copula_family = "mixed"
                log.info("[%s] Copula covariance (mixed) computed", match_id)
            except Exception as e:
                log.warning("[%s] Copula failed: %s. Using shrinkage.", match_id, e)
                empirical_cov = np.cov(all_scores_combined.T)
                cov = shrinkage_covariance(empirical_cov, structural_covariance(context.players))
                augments.copula_family = "shrinkage"
        else:
            empirical_cov = np.cov(all_scores_combined.T)
            structural = structural_covariance(context.players)
            cov = shrinkage_covariance(empirical_cov, structural, alpha=0.3)
            augments.copula_family = "shrinkage"

        # ── 7. Percentiles ────────────────────────────────────────────────
        player_ids = [p.id for p in context.players]
        percentiles = compute_percentiles(all_scores_combined, player_ids)
        floor_arr, median_arr, ceiling_arr = percentile_arrays(percentiles, context.players)

        # ── 8. Sentiment → ownership modifiers ───────────────────────────
        sentiment_modifiers = {}
        if self.use_sentiment and self._sentiment is not None:
            try:
                # Pull any buffered posts for players in the pool
                batch = self._sentiment.process_batch(player_ids)
                sentiment_modifiers = self._sentiment.get_ownership_modifiers(batch)
                augments.sentiment_modifiers = dict(sentiment_modifiers)
                log.info("[%s] Sentiment: %d players scored", match_id, len(batch))
            except Exception as e:
                log.warning("[%s] Sentiment pipeline failed: %s", match_id, e)

        # ── 9. Wisdom of Crowds aggregation ──────────────────────────────
        ownership_dict: dict[str, float] = {}
        if self._wisdom is not None:
            try:
                # Try to load previously cached wisdom projections
                cached = self._wisdom.load(match_id, player_ids)
                if cached:
                    # Rebuild from cached + sentiment
                    wisdom_proj = self._wisdom.from_internal_model(
                        {pid: type('O', (), {'projected_ownership': v.consensus_ownership})()
                         for pid, v in cached.items()},
                        ceiling={p.id: float(ceiling_arr[i]) for i, p in enumerate(context.players)},
                        sentiment_modifiers=sentiment_modifiers,
                    )
                else:
                    # Fall back to internal ownership model
                    ow_model = OwnershipModel()
                    internal_ow = ow_model.project(
                        players=context.players, mu=mu, ceiling=ceiling_arr
                    )
                    wisdom_proj = self._wisdom.from_internal_model(
                        internal_ow,
                        ceiling={p.id: float(ceiling_arr[i]) for i, p in enumerate(context.players)},
                        sentiment_modifiers=sentiment_modifiers,
                    )
                ownership_dict = {pid: p.final_ownership for pid, p in wisdom_proj.items()}
                augments.wisdom_projections = {
                    pid: {"consensus": p.consensus_ownership, "final": p.final_ownership,
                          "is_differential": p.is_differential}
                    for pid, p in wisdom_proj.items()
                }
                log.info("[%s] Wisdom aggregation: %d players", match_id, len(wisdom_proj))
            except Exception as e:
                log.warning("[%s] Wisdom aggregation failed: %s", match_id, e)

        # Fall back to internal ownership model
        if not ownership_dict:
            ow_model = OwnershipModel()
            ownership = ow_model.project(
                players=context.players, mu=mu, ceiling=ceiling_arr
            )
            ownership_dict = {p.id: o.projected_ownership for p, o in
                              zip(context.players, ownership.values())}
            ownership = ownership  # keep full OwnershipProjection objects
        else:
            # Build OwnershipProjection-like objects for downstream
            ow_model = OwnershipModel()
            ownership = ow_model.project(
                players=context.players, mu=mu, ceiling=ceiling_arr
            )

        # ── 10. Dirichlet opponent simulation ─────────────────────────────
        if self.use_dirichlet and _DIRICHLET_AVAILABLE:
            try:
                d_sim = DirichletOpponentSimulator(
                    players=context.players,
                    ownership_pct=ownership_dict,
                    n_opponents=min(5000, 10_000),   # cap for latency
                    concentration=15.0,
                )
                opp_field = d_sim.simulate_field(player_mu=mu)
                # Use expected score as "your score" proxy for comparison
                dummy_score = float(mu.sum() * 0.5)
                opp_field = d_sim.compare_to_field(
                    list(range(min(11, len(context.players)))),
                    dummy_score, opp_field
                )
                augments.win_probability = opp_field.win_probability
                augments.top10_probability = opp_field.top10_probability
                augments.isolation_count = opp_field.isolation_count
                log.info(
                    "[%s] Dirichlet: win_prob=%.3f, top10=%.3f, isolation=%d",
                    match_id, opp_field.win_probability,
                    opp_field.top10_probability, opp_field.isolation_count
                )
            except Exception as e:
                log.warning("[%s] Dirichlet simulation failed: %s", match_id, e)

        # ── 11. Late news & DNP ───────────────────────────────────────────
        ceiling_dict = {p.id: float(ceiling_arr[i]) for i, p in enumerate(context.players)}
        self.late_news.detect_trap_players(context.players, ownership, ceiling_dict)
        hard_excl = self.late_news.get_hard_exclusions()
        if hard_excl:
            log.info("[%s] Hard-excluded: %s", match_id, hard_excl)
        for i, p in enumerate(context.players):
            if p.id in hard_excl:
                mu[i] = -9999.0

        # ── 12. Contest optimization ──────────────────────────────────────
        t_opt = time.perf_counter()
        optimizer = ContestOptimizer(
            players=context.players, mu=mu, floor=floor_arr,
            ceiling=ceiling_arr, cov=cov, ownership=ownership, contest="h2h",
        )
        h2h_results = optimizer.solve(n_lineups=1)

        gl_optimizer = ContestOptimizer(
            players=context.players, mu=mu, floor=floor_arr,
            ceiling=ceiling_arr, cov=cov, ownership=ownership, contest="gl",
        )
        gl_results = gl_optimizer.solve(n_lineups=self.n_gl_lineups)
        opt_elapsed = time.perf_counter() - t_opt
        log.info("[%s] Optimization: %.2fs", match_id, opt_elapsed)

        # ── 13. Explainability ────────────────────────────────────────────
        rc_h2h, rc_gl = [], []
        if h2h_results:
            rc_h2h = self._explainer.explain(
                h2h_results[0], context.players, mu,
                percentiles, ownership, overs_alloc, venue_adj,
            )
        if gl_results:
            rc_gl = self._explainer.explain(
                gl_results[0], context.players, mu,
                percentiles, ownership, overs_alloc, venue_adj,
            )

        total_elapsed = time.perf_counter() - t0
        log.info("[%s] Total: %.2fs (budget: 30s)", match_id, total_elapsed)

        return FullOrchestratorResult(
            match_id=match_id,
            h2h_lineup=h2h_results[0] if h2h_results else None,
            gl_lineups=gl_results,
            reason_codes_h2h=rc_h2h,
            reason_codes_gl=rc_gl,
            augments=augments,
            timing={
                "simulation_s": round(sim_elapsed, 2),
                "optimization_s": round(opt_elapsed, 2),
                "total_s": round(total_elapsed, 2),
            },
        )

    def ingest_sentiment_post(
        self,
        text: str,
        player_id: str,
        player_name: str,
        is_expert: bool = False,
    ) -> None:
        """Buffer a social post for the next pipeline run."""
        if self._sentiment is not None:
            self._sentiment.ingest_post(text, player_id, player_name, is_expert)

    def record_match_results(
        self, match_id: str, player_scores: dict[str, float]
    ) -> None:
        for player_id, score in player_scores.items():
            self.fs.record_fantasy_score(player_id, score)
        log.info("[%s] Recorded %d player scores", match_id, len(player_scores))

    def _load_recent_deliveries(self, venue_id: str) -> list[int]:
        """Load recent delivery outcome sequence from FeatureStore for HMM."""
        try:
            from src.simulation.transition import OUTCOMES
            raw = self.fs._get(f"d11:recent_deliveries:{venue_id}")
            if raw:
                import json
                return json.loads(raw)
        except Exception:
            pass
        return []
