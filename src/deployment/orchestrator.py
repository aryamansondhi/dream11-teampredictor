"""
Execution Orchestrator.

Called on every toss webhook. Coordinates:
  1. Parse incoming payload → MatchContext
  2. Enrich players with ELO / EWMA from FeatureStore
  3. Load venue prior and transition matrix
  4. Run Monte Carlo simulation
  5. Compute structural + shrinkage covariance
  6. Run MILP optimizer (both H2H and Grand League variants)
  7. Persist results to DB / return to caller
  8. Record fantasy scores after match (for EWMA updates)

Designed to run inside AWS Lambda or any serverless runtime.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from config.settings import MONTE_CARLO_ITERATIONS
from src.data.feature_store import FeatureStore
from src.data.live_api import parse_webhook_payload
from src.data.models import MatchContext
from src.optimizer.solver import LineupResult, optimize_lineup
from src.simulation.covariance import shrinkage_covariance, structural_covariance
from src.simulation.monte_carlo import MonteCarloSimulator

log = logging.getLogger(__name__)


@dataclass
class OrchestratorResult:
    match_id: str
    h2h_lineup: Optional[LineupResult]
    gl_lineup: Optional[LineupResult]
    simulation_seconds: float
    optimization_seconds: float
    total_seconds: float


class Orchestrator:
    """
    Single-use orchestrator per toss event.

    Usage
    -----
    orch = Orchestrator()
    result = orch.run(webhook_payload)
    """

    def __init__(self, feature_store: Optional[FeatureStore] = None) -> None:
        self.fs = feature_store or FeatureStore()

    def run(self, payload: dict) -> OrchestratorResult:
        t_start = time.perf_counter()
        match_id = str(payload.get("match_id", "unknown"))
        log.info("[%s] Orchestrator started", match_id)

        # ── 1. Parse payload ───────────────────────────────────────────
        context: MatchContext = parse_webhook_payload(payload)

        # ── 2. Enrich players from feature store ──────────────────────
        self.fs.enrich_players(context.players)

        # Load venue prior
        context.venue_prior = self.fs.load_venue_prior(context.venue_id)

        # Load historical transition matrix (may be None → uses defaults)
        historical_matrix = self.fs.load_transition_matrix(context.venue_id)

        # ── 3. Monte Carlo simulation ─────────────────────────────────
        t_sim = time.perf_counter()
        simulator = MonteCarloSimulator(
            context=context,
            historical_matrix=historical_matrix,
            n_iterations=MONTE_CARLO_ITERATIONS,
        )
        sim_result = simulator.run()
        sim_elapsed = time.perf_counter() - t_sim
        log.info("[%s] Simulation done in %.2fs", match_id, sim_elapsed)

        # ── 4. Covariance ─────────────────────────────────────────────
        structural = structural_covariance(context.players)
        cov = shrinkage_covariance(sim_result.cov, structural, alpha=0.3)

        # ── 5. MILP optimization ──────────────────────────────────────
        t_opt = time.perf_counter()

        h2h_results = optimize_lineup(
            players=context.players,
            mu=sim_result.mu,
            cov=cov,
            contest="h2h",
            n_lineups=1,
        )
        gl_results = optimize_lineup(
            players=context.players,
            mu=sim_result.mu,
            cov=cov,
            contest="gl",
            n_lineups=5,    # generate 5 diverse lineups for grand leagues
        )
        opt_elapsed = time.perf_counter() - t_opt
        log.info("[%s] Optimization done in %.2fs", match_id, opt_elapsed)

        total_elapsed = time.perf_counter() - t_start
        log.info("[%s] Total orchestration: %.2fs", match_id, total_elapsed)

        return OrchestratorResult(
            match_id=match_id,
            h2h_lineup=h2h_results[0] if h2h_results else None,
            gl_lineup=gl_results[0] if gl_results else None,
            simulation_seconds=sim_elapsed,
            optimization_seconds=opt_elapsed,
            total_seconds=total_elapsed,
        )

    def record_match_results(self, match_id: str, player_scores: dict[str, float]) -> None:
        """
        Call this after a match completes to update EWMA history.

        player_scores: {player_id -> actual_fantasy_score}
        """
        for player_id, score in player_scores.items():
            self.fs.record_fantasy_score(player_id, score)
        log.info("[%s] Recorded %d player scores", match_id, len(player_scores))
