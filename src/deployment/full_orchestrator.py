"""
Full Orchestrator (v2) — integrates all addendum modules.

Pipeline:
  1. Parse webhook → MatchContext
  2. Enrich players (ELO, EWMA) from FeatureStore
  3. Detect game scripts (venue-aware)
  4. For each game script: run Monte Carlo with script-modified transitions
  5. Compute composite mu (probability-weighted across scripts)
  6. Apply opportunity layer:
       - Impact player adjustments
       - Fielding bonus
       - Venue context (dew, boundary, toss)
       - Overs allocation (death multiplier for bowlers)
  7. Compute percentiles + covariance
  8. Project ownership
  9. Apply late news / DNP flags
  10. Run contest optimizer (H2H cash + GPP multi-entry with ownership cap)
  11. Generate explainability reason codes
  12. Persist results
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

log = logging.getLogger(__name__)


@dataclass
class FullOrchestratorResult:
    match_id: str
    h2h_lineup: Optional[LineupResult] = None
    gl_lineups: list[LineupResult] = field(default_factory=list)
    reason_codes_h2h: list = field(default_factory=list)
    reason_codes_gl: list = field(default_factory=list)
    timing: dict = field(default_factory=dict)


class FullOrchestrator:
    """
    Complete production-grade orchestrator including all addendum modules.
    """

    def __init__(
        self,
        feature_store: Optional[FeatureStore] = None,
        n_gl_lineups: int = 5,
        n_mc_iterations: int = MONTE_CARLO_ITERATIONS,
        is_day_night: bool = True,
    ) -> None:
        self.fs = feature_store or FeatureStore()
        self.n_gl_lineups = n_gl_lineups
        self.n_mc_iterations = n_mc_iterations
        self.is_day_night = is_day_night

        self.late_news = LateNewsProcessor()
        self.backtester = Backtester()
        self._explainer = ExplainabilityLogger()

    def run(self, payload: dict) -> FullOrchestratorResult:
        t0 = time.perf_counter()
        match_id = str(payload.get("match_id", "unknown"))
        log.info("[%s] FullOrchestrator started", match_id)

        # ── 1. Parse & enrich ──────────────────────────────────────────
        context: MatchContext = parse_webhook_payload(payload)
        self.fs.enrich_players(context.players)
        context.venue_prior = self.fs.load_venue_prior(context.venue_id)
        historical_matrix = self.fs.load_transition_matrix(context.venue_id)

        # ── 2. Game scripts ────────────────────────────────────────────
        scripts = build_game_scripts(context.venue_prior)
        base_priors_builder = lambda: None  # resolved inside simulator

        # ── 3. Monte Carlo per game script ─────────────────────────────
        t_sim = time.perf_counter()
        script_mus = []
        all_scores_combined = None

        for script in scripts:
            sim = MonteCarloSimulator(
                context=context,
                historical_matrix=historical_matrix,
                n_iterations=max(200, self.n_mc_iterations // len(scripts)),
            )
            # Patch phase priors with script modifier
            from src.simulation.transition import build_phase_priors
            base_priors = build_phase_priors(historical_matrix)
            sim.phase_priors = apply_script_modifier(base_priors, script)

            result = sim.run()
            script_mus.append((script, result.mu))

            if all_scores_combined is None:
                all_scores_combined = result.all_scores
            else:
                all_scores_combined = np.vstack([all_scores_combined, result.all_scores])

        mu = composite_mu_across_scripts(script_mus)
        sim_elapsed = time.perf_counter() - t_sim
        log.info("[%s] Game-script simulation: %.2fs", match_id, sim_elapsed)

        # ── 4. Opportunity layer ───────────────────────────────────────
        # Impact player adjustments
        impact_model = ImpactPlayerModel()
        impact_adj = impact_model.compute(context)
        mu = apply_impact_adjustments(mu, context.players, impact_adj)

        # Fielding bonus
        overs_engine = OversAllocationEngine()
        from src.data.models import Role
        bowlers = [p for p in context.players if p.role in (Role.BOWL, Role.AR)]
        overs_alloc = overs_engine.predict(bowlers)
        spin_overs = sum(
            a.phase_dist.get("middle", 0)
            for a in overs_alloc.values()
        ) * 0.45  # approx spin fraction of middle overs

        fielding_model = FieldingModel()
        fielding_exp = fielding_model.compute(context.players, context.venue_prior, spin_overs)
        mu = apply_fielding_bonus(mu, context.players, fielding_exp)

        # Venue context
        venue_model = VenueContextModel(is_day_night=self.is_day_night)
        venue_adj = venue_model.compute(context)
        mu = apply_venue_adjustments(mu, context.players, venue_adj)

        # ── 5. Covariance ──────────────────────────────────────────────
        empirical_cov = np.cov(all_scores_combined.T)
        structural = structural_covariance(context.players)
        cov = shrinkage_covariance(empirical_cov, structural, alpha=0.3)

        # ── 6. Percentiles ─────────────────────────────────────────────
        player_ids = [p.id for p in context.players]
        percentiles = compute_percentiles(all_scores_combined, player_ids)
        floor_arr, median_arr, ceiling_arr = percentile_arrays(percentiles, context.players)

        # ── 7. Ownership projection ────────────────────────────────────
        ow_model = OwnershipModel()
        ownership = ow_model.project(
            players=context.players,
            mu=mu,
            ceiling=ceiling_arr,
        )

        # ── 8. Late news & DNP ─────────────────────────────────────────
        ceiling_dict = {p.id: float(ceiling_arr[i]) for i, p in enumerate(context.players)}
        self.late_news.detect_trap_players(context.players, ownership, ceiling_dict)
        hard_excl = self.late_news.get_hard_exclusions()
        if hard_excl:
            log.info("[%s] Hard-excluded players: %s", match_id, hard_excl)

        # Zero out excluded players' mu
        for i, p in enumerate(context.players):
            if p.id in hard_excl:
                mu[i] = -9999.0

        # ── 9. Contest optimization ────────────────────────────────────
        t_opt = time.perf_counter()
        optimizer = ContestOptimizer(
            players=context.players,
            mu=mu,
            floor=floor_arr,
            ceiling=ceiling_arr,
            cov=cov,
            ownership=ownership,
            contest="h2h",
        )
        h2h_results = optimizer.solve(n_lineups=1)

        gl_optimizer = ContestOptimizer(
            players=context.players,
            mu=mu,
            floor=floor_arr,
            ceiling=ceiling_arr,
            cov=cov,
            ownership=ownership,
            contest="gl",
        )
        gl_results = gl_optimizer.solve(n_lineups=self.n_gl_lineups)
        opt_elapsed = time.perf_counter() - t_opt
        log.info("[%s] Optimization: %.2fs", match_id, opt_elapsed)

        # ── 10. Explainability ─────────────────────────────────────────
        mu_dict = {p.id: float(mu[i]) for i, p in enumerate(context.players)}

        rc_h2h = []
        if h2h_results:
            rc_h2h = self._explainer.explain(
                h2h_results[0], context.players, mu,
                percentiles, ownership, overs_alloc, venue_adj,
            )

        rc_gl = []
        if gl_results:
            rc_gl = self._explainer.explain(
                gl_results[0], context.players, mu,
                percentiles, ownership, overs_alloc, venue_adj,
            )

        total_elapsed = time.perf_counter() - t0
        log.info("[%s] Total: %.2fs", match_id, total_elapsed)

        return FullOrchestratorResult(
            match_id=match_id,
            h2h_lineup=h2h_results[0] if h2h_results else None,
            gl_lineups=gl_results,
            reason_codes_h2h=rc_h2h,
            reason_codes_gl=rc_gl,
            timing={
                "simulation_s": round(sim_elapsed, 2),
                "optimization_s": round(opt_elapsed, 2),
                "total_s": round(total_elapsed, 2),
            },
        )

    def record_match_results(self, match_id: str, player_scores: dict[str, float]) -> None:
        for player_id, score in player_scores.items():
            self.fs.record_fantasy_score(player_id, score)
        log.info("[%s] Recorded %d player scores", match_id, len(player_scores))
