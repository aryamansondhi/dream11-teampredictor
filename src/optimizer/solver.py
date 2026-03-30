"""
MILP Lineup Optimizer using Google OR-Tools CP-SAT solver.

Solves the constrained team selection problem:

  Maximize:  Σ adjusted_score_i * x_i
             + Σ (μ_i * x_i) * c_i      (captain 2× bonus → +1× extra)
             + Σ (0.5 * μ_i * x_i) * v_i (vc 1.5× bonus → +0.5× extra)

  Subject to:
    Σ salary_i * x_i  ≤  budget
    Σ x_i             =  11
    Σ c_i             =  1
    Σ v_i             =  1
    c_i ≤ x_i,  v_i ≤ x_i       (can't captain undrafted player)
    c_i + v_i ≤ 1                (captain ≠ vice-captain)
    role constraints (WK, BAT, AR, BOWL min/max)
    overseas constraint (≤ 4)
    max players from one team (≤ 10, platform default)

OR-Tools CP-SAT works with integers, so we scale floats to integers
using a precision factor (SCALE = 100 → 2 decimal places).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ortools.sat.python import cp_model

from config.settings import (
    SALARY_BUDGET,
    TEAM_SIZE,
    MAX_FOREIGN_PLAYERS,
    ROLE_LIMITS,
    RISK_LAMBDA_HEAD2HEAD,
    RISK_LAMBDA_GRAND_LEAGUE,
)
from src.data.models import Player, Role
from src.simulation.covariance import risk_adjusted_scores

log = logging.getLogger(__name__)

SCALE = 100          # float → int scaling factor
MAX_PLAYERS_PER_TEAM = 10


@dataclass
class LineupResult:
    players: list[Player]        # 11 selected players
    captain: Player
    vice_captain: Player
    expected_score: float        # raw μ sum for the 11
    risk_adjusted_score: float   # objective value (risk-penalised)
    captain_adjusted_score: float  # with 2× captain + 1.5× vc bonuses

    def summary(self) -> str:
        lines = [
            f"Expected score : {self.captain_adjusted_score:.1f} pts",
            f"Risk-adjusted  : {self.risk_adjusted_score:.1f} pts",
            "",
            f"{'Name':<22} {'Team':<12} {'Role':<6} {'Salary':>7} {'μ':>7}",
            "─" * 60,
        ]
        for p in self.players:
            tag = " (C)" if p.id == self.captain.id else (" (VC)" if p.id == self.vice_captain.id else "")
            lines.append(
                f"{p.name+tag:<22} {p.team:<12} {p.role.value:<6} {p.salary:>7.1f} {p.recent_form_ewma:>7.1f}"
            )
        return "\n".join(lines)


class LineupOptimizer:
    """
    Builds and solves the MILP for a single contest type.

    Parameters
    ----------
    players : list of Player   (exactly 22, enriched with ELO / EWMA)
    mu      : np.ndarray       expected fantasy scores from Monte Carlo
    cov     : np.ndarray       covariance matrix
    contest : "h2h" | "gl"    head-to-head vs grand league (different λ)
    budget  : float            salary cap (default from settings)
    """

    def __init__(
        self,
        players: list[Player],
        mu: np.ndarray,
        cov: np.ndarray,
        contest: str = "h2h",
        budget: float = SALARY_BUDGET,
    ) -> None:
        self.players = players
        self.n = len(players)
        self.mu = mu
        self.cov = cov
        self.budget = budget
        self.lam = RISK_LAMBDA_HEAD2HEAD if contest == "h2h" else RISK_LAMBDA_GRAND_LEAGUE

        # Risk-adjusted scores (μ - λ * σ²)
        self.adj_scores = risk_adjusted_scores(mu, cov, self.lam)

    def solve(self, n_solutions: int = 1) -> list[LineupResult]:
        """
        Solve the MILP and return up to *n_solutions* lineups.

        For n_solutions > 1, applies a no-duplicate constraint after
        each solution to diversify the lineup pool.
        """
        results = []
        forbidden: list[frozenset[str]] = []

        for _ in range(n_solutions):
            result = self._solve_once(forbidden)
            if result is None:
                break
            results.append(result)
            forbidden.append(frozenset(p.id for p in result.players))

        return results

    def _solve_once(self, forbidden: list[frozenset[str]]) -> Optional[LineupResult]:
        model = cp_model.CpModel()

        # ── Decision variables ─────────────────────────────────────────
        x = [model.NewBoolVar(f"x_{i}") for i in range(self.n)]   # draft
        c = [model.NewBoolVar(f"c_{i}") for i in range(self.n)]   # captain
        v = [model.NewBoolVar(f"v_{i}") for i in range(self.n)]   # vice-captain

        # ── Objective ──────────────────────────────────────────────────
        # Scale to integers (CP-SAT is integer-only)
        adj_int = [int(round(s * SCALE)) for s in self.adj_scores]
        mu_int  = [int(round(m * SCALE)) for m in self.mu]

        # Base: risk-adjusted score for each drafted player
        obj_terms = [adj_int[i] * x[i] for i in range(self.n)]
        # Captain bonus: +1× μ_i (on top of base)
        obj_terms += [mu_int[i] * c[i] for i in range(self.n)]
        # Vice-captain bonus: +0.5× μ_i
        obj_terms += [int(round(0.5 * mu_int[i])) * v[i] for i in range(self.n)]

        model.Maximize(sum(obj_terms))

        # ── Hard constraints ───────────────────────────────────────────

        # Salary cap (scaled to avoid float precision)
        salary_int = [int(round(p.salary * SCALE)) for p in self.players]
        budget_int = int(round(self.budget * SCALE))
        model.Add(sum(salary_int[i] * x[i] for i in range(self.n)) <= budget_int)

        # Team size
        model.Add(sum(x) == TEAM_SIZE)

        # Exactly one captain and one vice-captain
        model.Add(sum(c) == 1)
        model.Add(sum(v) == 1)

        # Captain / VC must be drafted; same player can't hold both
        for i in range(self.n):
            model.Add(c[i] <= x[i])
            model.Add(v[i] <= x[i])
            model.Add(c[i] + v[i] <= 1)

        # Role constraints
        for role, (mn, mx) in ROLE_LIMITS.items():
            role_indices = [i for i, p in enumerate(self.players) if p.role.value == role]
            drafted_role = [x[i] for i in role_indices]
            if drafted_role:
                model.Add(sum(drafted_role) >= mn)
                model.Add(sum(drafted_role) <= mx)

        # Foreign player limit
        overseas_idx = [i for i, p in enumerate(self.players) if p.is_overseas]
        if overseas_idx:
            model.Add(sum(x[i] for i in overseas_idx) <= MAX_FOREIGN_PLAYERS)

        # Max players from a single team
        teams = list({p.team for p in self.players})
        for team in teams:
            team_idx = [i for i, p in enumerate(self.players) if p.team == team]
            model.Add(sum(x[i] for i in team_idx) <= MAX_PLAYERS_PER_TEAM)

        # Exclude previously found lineups
        for lineup_set in forbidden:
            lineup_indices = [i for i, p in enumerate(self.players) if p.id in lineup_set]
            # At least one player must differ
            model.Add(sum(x[i] for i in lineup_indices) <= TEAM_SIZE - 1)

        # ── Solve ──────────────────────────────────────────────────────
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 30.0
        solver.parameters.num_search_workers = 4
        status = solver.Solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            log.error("Optimizer returned status: %s", solver.StatusName(status))
            return None

        # ── Extract solution ───────────────────────────────────────────
        selected = [self.players[i] for i in range(self.n) if solver.Value(x[i]) == 1]
        captain_idx = next(i for i in range(self.n) if solver.Value(c[i]) == 1)
        vc_idx = next(i for i in range(self.n) if solver.Value(v[i]) == 1)
        captain = self.players[captain_idx]
        vc = self.players[vc_idx]

        raw_mu = float(sum(self.mu[i] for i in range(self.n) if solver.Value(x[i]) == 1))
        risk_adj = solver.ObjectiveValue() / SCALE
        cap_score = (
            raw_mu
            + self.mu[captain_idx]          # extra 1× for captain
            + 0.5 * self.mu[vc_idx]         # extra 0.5× for VC
        )

        return LineupResult(
            players=selected,
            captain=captain,
            vice_captain=vc,
            expected_score=raw_mu,
            risk_adjusted_score=risk_adj,
            captain_adjusted_score=cap_score,
        )


def optimize_lineup(
    players: list[Player],
    mu: np.ndarray,
    cov: np.ndarray,
    contest: str = "h2h",
    n_lineups: int = 1,
    budget: float = SALARY_BUDGET,
) -> list[LineupResult]:
    """
    Convenience wrapper.  Returns a list of up to *n_lineups* LineupResults.
    """
    opt = LineupOptimizer(players=players, mu=mu, cov=cov, contest=contest, budget=budget)
    return opt.solve(n_solutions=n_lineups)
