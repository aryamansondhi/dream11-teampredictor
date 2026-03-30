"""
Late-Swap MILP Optimizer.

After match start, some players become unavailable (DNS/DNP) while others
are confirmed starters. This module solves the restricted re-optimization
problem that fixes already-started game players and re-optimizes only the
remaining swappable slots.

Architecture (from compendium Module 5)
-----------------------------------------
  1. State reduction: x_i = 1 forced for players in started games
                      x_i = 0 forced for confirmed DNS/DNP players
  2. Adaptive λ adjustment:
       - On underperformance (current_score < floor × 0.8): increase λ (risk-off)
       - On lead (current_score > floor × 1.2): decrease λ (more upside)
  3. Warm-start: load previous solution as hint to CP-SAT
                 (branch-and-bound warm start via SolveWithSolutionCallback)
  4. Role rebalancing: re-check role constraints after fixing locked players

Key assumptions
---------------
  - "Lock" players are those whose match has already started (cannot swap)
  - "Exclude" players are confirmed DNS/DNP after deadline
  - "Free" players are from matches yet to start — can be freely swapped
  - Budget tracking: locked players' salaries are deducted first

Output
------
  LateSwapResult: updated lineup, swaps made, new expected score,
                  updated captain/vc, locked_players list
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from ortools.sat.python import cp_model

from config.settings import (
    SALARY_BUDGET,
    TEAM_SIZE,
    MAX_FOREIGN_PLAYERS,
    ROLE_LIMITS,
)
from src.data.models import Player, Role
from src.optimizer.solver import LineupResult, SCALE, MAX_PLAYERS_PER_TEAM

log = logging.getLogger(__name__)

# Adaptive λ parameters
LAMBDA_BASE = 0.5
LAMBDA_UNDERPERFORM_BOOST = 0.20   # add when trailing badly
LAMBDA_LEAD_REDUCTION = 0.15       # subtract when comfortably ahead
FLOOR_UNDERPERFORM_RATIO = 0.80
FLOOR_LEAD_RATIO = 1.20


@dataclass
class LateSwapResult:
    players: list[Player]
    captain: Player
    vice_captain: Player
    expected_score: float
    swaps_made: list[tuple[str, str]]        # [(removed_id, added_id), ...]
    locked_players: list[Player]
    excluded_players: list[str]
    adaptive_lambda: float
    status: str                              # "OPTIMAL" | "FEASIBLE" | "INFEASIBLE"


class LateSwapOptimizer:
    """
    Re-optimizer for in-progress match lineups.

    Parameters
    ----------
    original_lineup    : the pre-toss optimized lineup
    all_players        : full 22-player pool (including unavailable)
    locked_ids         : player IDs whose match has already started
    excluded_ids       : confirmed DNS/DNP player IDs (hard exclude)
    current_score      : actual cumulative score so far
    floor_score        : H2H floor target (e.g. 60% of mu)
    risk_lambda        : base risk aversion λ (adaptive adjustment applied on top)
    """

    def __init__(
        self,
        original_lineup: LineupResult,
        all_players: list[Player],
        locked_ids: Optional[list[str]] = None,
        excluded_ids: Optional[list[str]] = None,
        current_score: float = 0.0,
        floor_score: float = 0.0,
        risk_lambda: float = LAMBDA_BASE,
    ) -> None:
        self.original_lineup = original_lineup
        self.all_players = all_players
        self.locked_ids = set(locked_ids or [])
        self.excluded_ids = set(excluded_ids or [])
        self.current_score = current_score
        self.floor_score = floor_score
        self.base_lambda = risk_lambda

        # Index helpers
        self._pid_to_player = {p.id: p for p in all_players}
        self._orig_ids = {p.id for p in original_lineup.players}

    def optimize(
        self,
        mu: np.ndarray,           # shape (n_players,) — updated mu vector
        cov: np.ndarray,          # shape (n_players, n_players)
    ) -> LateSwapResult:
        """
        Run late-swap re-optimization.

        mu and cov correspond to self.all_players order.
        """
        n = len(self.all_players)
        assert len(mu) == n, f"mu length mismatch: {len(mu)} != {n}"

        lam = self._compute_adaptive_lambda()
        log.info("Late-swap optimizer: λ=%.3f, locked=%d, excluded=%d",
                 lam, len(self.locked_ids), len(self.excluded_ids))

        # Variance (diagonal of covariance) for risk penalty
        var = np.diag(cov).clip(0)
        adj_mu = mu - lam * np.sqrt(var)

        # Scale to integers
        mu_int = np.round(adj_mu * SCALE).astype(int)

        # Identify player categories
        locked_in_lineup = []
        locked_not_in_lineup = []
        excluded = []
        free = []

        for i, p in enumerate(self.all_players):
            if p.id in self.excluded_ids:
                excluded.append(i)
            elif p.id in self.locked_ids:
                if p.id in self._orig_ids:
                    locked_in_lineup.append(i)
                else:
                    locked_not_in_lineup.append(i)
            else:
                free.append(i)

        # --- Build CP-SAT model ---
        model = cp_model.CpModel()

        x = [model.NewBoolVar(f"x_{i}") for i in range(n)]
        c = [model.NewBoolVar(f"c_{i}") for i in range(n)]
        v = [model.NewBoolVar(f"v_{i}") for i in range(n)]

        # Hard exclusions (DNS/DNP)
        for i in excluded:
            model.Add(x[i] == 0)
            model.Add(c[i] == 0)
            model.Add(v[i] == 0)

        # Lock players who are already in lineup and started
        for i in locked_in_lineup:
            model.Add(x[i] == 1)

        # Lock out players from started games not in original lineup
        for i in locked_not_in_lineup:
            model.Add(x[i] == 0)

        # Team size = 11
        model.Add(sum(x) == TEAM_SIZE)

        # Budget constraint (locked player salaries deducted)
        locked_salary = sum(
            self.all_players[i].salary for i in locked_in_lineup
        )
        remaining_budget = int((SALARY_BUDGET - locked_salary) * SCALE)
        free_and_new = [i for i in range(n)
                        if i not in locked_in_lineup
                        and i not in locked_not_in_lineup
                        and i not in excluded]
        model.Add(
            sum(int(self.all_players[i].salary * SCALE) * x[i]
                for i in free_and_new)
            <= remaining_budget
        )

        # Role constraints
        role_idx: dict[str, list[int]] = {r: [] for r in ROLE_LIMITS}
        for i, p in enumerate(self.all_players):
            role_key = p.role.value if hasattr(p.role, "value") else str(p.role)
            if role_key in role_idx:
                role_idx[role_key].append(i)

        for role_key, (rmin, rmax) in ROLE_LIMITS.items():
            idxs = role_idx.get(role_key, [])
            if idxs:
                model.Add(sum(x[i] for i in idxs) >= rmin)
                model.Add(sum(x[i] for i in idxs) <= rmax)

        # Overseas cap
        model.Add(
            sum(x[i] for i, p in enumerate(self.all_players) if p.is_overseas)
            <= MAX_FOREIGN_PLAYERS
        )

        # Max 10 per team
        teams = set(p.team for p in self.all_players)
        for team in teams:
            team_idx = [i for i, p in enumerate(self.all_players) if p.team == team]
            model.Add(sum(x[i] for i in team_idx) <= MAX_PLAYERS_PER_TEAM)

        # Captain / VC constraints
        model.Add(sum(c) == 1)
        model.Add(sum(v) == 1)
        for i in range(n):
            model.Add(c[i] <= x[i])
            model.Add(v[i] <= x[i])
            model.Add(c[i] + v[i] <= 1)

        # Objective: risk-adjusted mu + captain bonuses
        obj_terms = []
        for i in range(n):
            obj_terms.append(mu_int[i] * x[i])
            obj_terms.append(mu_int[i] * c[i])       # captain +1× extra
            obj_terms.append(mu_int[i] // 2 * v[i])  # vc +0.5× extra

        model.Maximize(sum(obj_terms))

        # Warm start: hint from previous solution
        for i, p in enumerate(self.all_players):
            if p.id in self._orig_ids:
                model.AddHint(x[i], 1)
                if p.id == self.original_lineup.captain.id:
                    model.AddHint(c[i], 1)
                elif p.id == self.original_lineup.vice_captain.id:
                    model.AddHint(v[i], 1)
            else:
                model.AddHint(x[i], 0)

        # Solve
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 10.0
        solver.parameters.num_search_workers = 2
        status = solver.Solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            log.error("Late-swap solver status: %s — returning original lineup",
                      solver.StatusName(status))
            return self._original_as_result(lam, "INFEASIBLE")

        # Extract solution
        selected = [self.all_players[i] for i in range(n) if solver.Value(x[i]) == 1]
        cap_idx = next((i for i in range(n) if solver.Value(c[i]) == 1), 0)
        vc_idx = next((i for i in range(n) if solver.Value(v[i]) == 1), 0)
        captain = self.all_players[cap_idx]
        vc = self.all_players[vc_idx]

        new_ids = {p.id for p in selected}
        swaps_out = self._orig_ids - new_ids
        swaps_in = new_ids - self._orig_ids
        swaps = list(zip(sorted(swaps_out), sorted(swaps_in)))

        exp_score = float(sum(mu[i] for i, p in enumerate(self.all_players)
                              if p.id in new_ids))
        locked_players = [p for p in selected if p.id in self.locked_ids]

        log.info(
            "Late-swap complete: %d swap(s), E[score]=%.1f, status=%s",
            len(swaps), exp_score, solver.StatusName(status)
        )

        return LateSwapResult(
            players=selected,
            captain=captain,
            vice_captain=vc,
            expected_score=exp_score,
            swaps_made=swaps,
            locked_players=locked_players,
            excluded_players=sorted(self.excluded_ids),
            adaptive_lambda=lam,
            status=solver.StatusName(status),
        )

    def _compute_adaptive_lambda(self) -> float:
        """
        Adaptively adjust λ based on current performance vs floor.

        Trailing badly → increase λ (risk-off, protect floor)
        Leading comfortably → decrease λ (more upside seeking)
        """
        if self.floor_score <= 0:
            return self.base_lambda

        ratio = self.current_score / max(self.floor_score, 1e-6)

        if ratio < FLOOR_UNDERPERFORM_RATIO:
            lam = self.base_lambda + LAMBDA_UNDERPERFORM_BOOST
            log.info("Underperforming (ratio=%.2f) → λ boosted to %.3f", ratio, lam)
        elif ratio > FLOOR_LEAD_RATIO:
            lam = max(0.0, self.base_lambda - LAMBDA_LEAD_REDUCTION)
            log.info("Leading comfortably (ratio=%.2f) → λ reduced to %.3f", ratio, lam)
        else:
            lam = self.base_lambda

        return round(lam, 4)

    def _original_as_result(
        self, lam: float, status: str
    ) -> LateSwapResult:
        """Return original lineup as fallback."""
        orig = self.original_lineup
        locked = [p for p in orig.players if p.id in self.locked_ids]
        return LateSwapResult(
            players=orig.players,
            captain=orig.captain,
            vice_captain=orig.vice_captain,
            expected_score=orig.expected_score,
            swaps_made=[],
            locked_players=locked,
            excluded_players=sorted(self.excluded_ids),
            adaptive_lambda=lam,
            status=status,
        )
