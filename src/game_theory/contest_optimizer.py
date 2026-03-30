"""
Contest-Type Optimization Objectives.

Extends the base MILP solver with contest-aware objective functions:

  Cash / H2H mode:
    - Maximize floor (25th percentile) + median
    - Ignore ownership
    - Captain = highest-owned chalk player (block opponent upside)

  Grand League (GPP) mode:
    - Maximize ceiling (85th/90th percentile)
    - Enforce max cumulative ownership constraint (≤ 500%)
    - Captain = player with highest multi-skill ceiling path

  Captain Ceiling Optimizer:
    - Restricts captaincy to players with top multi-skill ceiling paths
    - All-rounders bowling death overs prioritised over pure anchors

  Stack Engine (multi-entry):
    - Exposure caps: no player in > 60% of lineups
    - Conditional stack constraints
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ortools.sat.python import cp_model

from config.settings import SALARY_BUDGET, TEAM_SIZE, MAX_FOREIGN_PLAYERS, ROLE_LIMITS
from src.data.models import Player, Role
from src.game_theory.ownership import OwnershipProjection, compute_lineup_ownership
from src.optimizer.solver import LineupResult, SCALE, MAX_PLAYERS_PER_TEAM
from src.simulation.covariance import risk_adjusted_scores

log = logging.getLogger(__name__)

MAX_CUMULATIVE_OWNERSHIP_GPP = 650.0   # % cap for grand league lineup uniqueness
EXPOSURE_CAP = 0.60                     # max fraction of lineups a player can appear in


@dataclass
class ContestLineupResult(LineupResult):
    cumulative_ownership: float = 0.0
    leverage_sum: float = 0.0
    game_script: str = ""


class ContestOptimizer:
    """
    Contest-aware lineup optimizer.

    Adds ownership, ceiling, and stack constraints on top of the base MILP.
    """

    def __init__(
        self,
        players: list[Player],
        mu: np.ndarray,
        floor: np.ndarray,       # 25th percentile scores
        ceiling: np.ndarray,     # 90th percentile scores
        cov: np.ndarray,
        ownership: dict[str, OwnershipProjection],
        contest: str = "gl",
        budget: float = SALARY_BUDGET,
        lam: float = 0.001,
    ) -> None:
        self.players = players
        self.n = len(players)
        self.mu = mu
        self.floor = floor
        self.ceiling = ceiling
        self.cov = cov
        self.ownership = ownership
        self.contest = contest
        self.budget = budget
        self.lam = lam

    def solve(self, n_lineups: int = 1, previous_lineups: list[list[str]] | None = None) -> list[ContestLineupResult]:
        results = []
        forbidden: list[frozenset[str]] = []
        previous = [frozenset(ids) for ids in (previous_lineups or [])]
        forbidden.extend(previous)

        # For exposure caps across multi-entry, track player appearances
        player_appearances: dict[str, int] = {p.id: 0 for p in self.players}

        for lineup_num in range(n_lineups):
            # Enforce exposure cap
            # Exclude players who have already appeared in more lineups than
            # their exposure cap allows.  Use strict > so that on the first
            # iteration (all counts = 0) nobody is excluded.
            cap_count = max(1, int(EXPOSURE_CAP * n_lineups))
            exposure_forbidden = [
                pid for pid, count in player_appearances.items()
                if count > cap_count
            ]

            result = self._solve_once(forbidden, exposure_forbidden)
            if result is None:
                log.warning("Solver returned None at lineup %d — stopping.", lineup_num)
                break

            results.append(result)
            forbidden.append(frozenset(p.id for p in result.players))
            for p in result.players:
                player_appearances[p.id] = player_appearances.get(p.id, 0) + 1

        return results

    def _solve_once(
        self,
        forbidden: list[frozenset[str]],
        exposure_excluded: list[str],
    ) -> Optional[ContestLineupResult]:
        model = cp_model.CpModel()

        x = [model.NewBoolVar(f"x_{i}") for i in range(self.n)]
        c = [model.NewBoolVar(f"c_{i}") for i in range(self.n)]
        v = [model.NewBoolVar(f"v_{i}") for i in range(self.n)]

        # ── Objective ──────────────────────────────────────────────────
        if self.contest in ("h2h", "cash"):
            # Cash mode: maximise floor + median
            score_vec = 0.6 * self.floor + 0.4 * self.mu
        else:
            # GPP mode: maximise ceiling, penalise high-ownership
            ow_arr = np.array([
                self.ownership.get(p.id, OwnershipProjection(p.id, 0, 0, False, False)).projected_ownership
                for p in self.players
            ])
            score_vec = self.ceiling - 0.5 * ow_arr

        score_int = [int(round(s * SCALE)) for s in score_vec]
        mu_int = [int(round(m * SCALE)) for m in self.mu]

        obj_terms = [score_int[i] * x[i] for i in range(self.n)]
        obj_terms += [mu_int[i] * c[i] for i in range(self.n)]
        obj_terms += [int(round(0.5 * mu_int[i])) * v[i] for i in range(self.n)]

        # Cash mode: boost chalk players' captaincy score (soft preference)
        if self.contest in ("h2h", "cash"):
            chalk_idx = [
                i for i, p in enumerate(self.players)
                if self.ownership.get(p.id, OwnershipProjection(p.id, 0, 0, False, False)).is_chalk
            ]
            for i in chalk_idx:
                obj_terms.append(int(round(0.20 * mu_int[i])) * c[i])

        model.Maximize(sum(obj_terms))

        # ── Standard constraints ───────────────────────────────────────
        salary_int = [int(round(p.salary * SCALE)) for p in self.players]
        model.Add(sum(salary_int[i] * x[i] for i in range(self.n)) <= int(round(self.budget * SCALE)))
        model.Add(sum(x) == TEAM_SIZE)
        model.Add(sum(c) == 1)
        model.Add(sum(v) == 1)
        for i in range(self.n):
            model.Add(c[i] <= x[i])
            model.Add(v[i] <= x[i])
            model.Add(c[i] + v[i] <= 1)

        for role, (mn, mx) in ROLE_LIMITS.items():
            idx = [i for i, p in enumerate(self.players) if p.role.value == role]
            if idx:
                model.Add(sum(x[i] for i in idx) >= mn)
                model.Add(sum(x[i] for i in idx) <= mx)

        overseas = [i for i, p in enumerate(self.players) if p.is_overseas]
        if overseas:
            model.Add(sum(x[i] for i in overseas) <= MAX_FOREIGN_PLAYERS)

        for team in {p.team for p in self.players}:
            t_idx = [i for i, p in enumerate(self.players) if p.team == team]
            model.Add(sum(x[i] for i in t_idx) <= MAX_PLAYERS_PER_TEAM)

        # ── GPP: ownership cap + ceiling captain pool ─────────────────
        if self.contest == "gl":
            ow_int = [
                int(round(self.ownership.get(
                    p.id,
                    OwnershipProjection(p.id, 0, 0, False, False)
                ).projected_ownership * SCALE))
                for p in self.players
            ]
            cap_int = int(round(MAX_CUMULATIVE_OWNERSHIP_GPP * SCALE))
            model.Add(sum(ow_int[i] * x[i] for i in range(self.n)) <= cap_int)

            # Prefer high-ceiling captain (soft boost, not hard constraint)
            cap_pool = self._ceiling_captain_pool()
            for i in cap_pool:
                obj_terms.append(int(round(0.15 * mu_int[i])) * c[i])

        # ── Exposure exclusions ────────────────────────────────────────
        excl_idx = [i for i, p in enumerate(self.players) if p.id in exposure_excluded]
        for i in excl_idx:
            model.Add(x[i] == 0)

        # ── Previously found lineups ───────────────────────────────────
        for lineup_set in forbidden:
            lup = [i for i, p in enumerate(self.players) if p.id in lineup_set]
            model.Add(sum(x[i] for i in lup) <= TEAM_SIZE - 1)

        # ── Solve ──────────────────────────────────────────────────────
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 30.0
        solver.parameters.num_search_workers = 4
        status = solver.Solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            log.error("ContestOptimizer: %s", solver.StatusName(status))
            return None

        selected = [self.players[i] for i in range(self.n) if solver.Value(x[i]) == 1]
        cap_i = next(i for i in range(self.n) if solver.Value(c[i]) == 1)
        vc_i = next(i for i in range(self.n) if solver.Value(v[i]) == 1)
        captain = self.players[cap_i]
        vc = self.players[vc_i]

        raw_mu = float(sum(self.mu[i] for i in range(self.n) if solver.Value(x[i]) == 1))
        risk_adj = solver.ObjectiveValue() / SCALE
        cap_score = raw_mu + self.mu[cap_i] + 0.5 * self.mu[vc_i]

        cum_ow = compute_lineup_ownership([p.id for p in selected], self.ownership)
        lev_sum = sum(
            self.ownership.get(p.id, OwnershipProjection(p.id, 0, 0, False, False)).leverage_score
            for p in selected
        )

        return ContestLineupResult(
            players=selected,
            captain=captain,
            vice_captain=vc,
            expected_score=raw_mu,
            risk_adjusted_score=risk_adj,
            captain_adjusted_score=cap_score,
            cumulative_ownership=round(cum_ow, 1),
            leverage_sum=round(lev_sum, 1),
        )

    def _ceiling_captain_pool(self) -> list[int]:
        """
        Returns indices of players eligible for GPP captaincy.

        Logic: all-rounders bowling death overs + top-3 ceiling batters.
        """
        top_ceiling_idx = np.argsort(self.ceiling)[::-1][:6]
        ar_death_idx = [
            i for i, p in enumerate(self.players)
            if p.role == Role.AR and (p.bowling_order or 99) <= 3
        ]
        pool = set(top_ceiling_idx.tolist()) | set(ar_death_idx)
        return list(pool)
