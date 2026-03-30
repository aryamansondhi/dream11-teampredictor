"""
Roster Percentage (Ownership) Projection.

Predicts what percentage of Dream11 users will draft each player —
the "public consensus" — and derives a Leverage Score.

  Leverage = 90th-percentile ceiling projection - projected ownership %

High leverage = high upside, underowned = differentiator in GPP contests.

Data sources (production):
  - Scraped fantasy analyst YouTube/article consensus (NLP summarisation)
  - Historical Dream11 ownership data (where available)
  - Salary and public recency bias proxies

This module provides a lightweight statistical model that uses salary,
recent form, and batting order as proxies when NLP data is absent.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.data.models import Player, Role

log = logging.getLogger(__name__)


@dataclass
class OwnershipProjection:
    player_id: str
    projected_ownership: float    # 0-100 (percent of lineups)
    leverage_score: float         # ceiling_p90 - ownership
    is_chalk: bool                # ownership > 40%
    is_contrarian: bool           # ownership < 10%


class OwnershipModel:
    """
    Projects public ownership for each player.

    Without scraped NLP data, uses a salary + form heuristic model:
      - Higher salary → higher ownership (public anchors on salary)
      - Recent form EWMA boosts ownership
      - Opening batters get an extra boost (recency bias)
      - WKs and prominent AR options also get a visibility bump
    """

    def project(
        self,
        players: list[Player],
        mu: np.ndarray,
        ceiling: np.ndarray,       # 90th percentile scores per player
        analyst_weights: dict[str, float] | None = None,
    ) -> dict[str, OwnershipProjection]:
        """
        analyst_weights: {player_id -> 0..1} external analyst consensus score.
        """
        n = len(players)
        raw = np.zeros(n)

        max_salary = max(p.salary for p in players)
        max_mu = mu.max() if mu.max() > 0 else 1.0

        for i, p in enumerate(players):
            # Salary normalised [0,1]
            salary_score = p.salary / max_salary

            # Form normalised
            form_score = p.recent_form_ewma / 100.0

            # Role visibility bump
            role_bump = {
                Role.WK:   0.10,
                Role.BAT:  0.05,
                Role.AR:   0.12,
                Role.BOWL: 0.03,
            }.get(p.role, 0.05)

            # Batting order premium (openers highly owned)
            order = p.batting_order or 99
            order_bump = max(0, (7 - order) * 0.02)

            # Analyst consensus
            analyst_score = (analyst_weights or {}).get(p.id, 0.5)

            raw[i] = (
                0.35 * salary_score
                + 0.20 * form_score
                + 0.20 * analyst_score
                + role_bump
                + order_bump
            )

        # Normalise to ownership distribution that sums to ~1100%
        # (11 players per team × 100% = 1100% total ownership across a pool)
        raw = np.clip(raw, 0, None)
        raw_sum = raw.sum()
        if raw_sum > 0:
            ownership_pct = raw / raw_sum * 1100.0
        else:
            ownership_pct = np.ones(n) * (1100.0 / n)

        result = {}
        for i, p in enumerate(players):
            ow = float(ownership_pct[i])
            lev = float(ceiling[i]) - ow
            result[p.id] = OwnershipProjection(
                player_id=p.id,
                projected_ownership=round(ow, 2),
                leverage_score=round(lev, 2),
                is_chalk=ow > 40.0,
                is_contrarian=ow < 10.0,
            )

        return result


def compute_lineup_ownership(lineup_player_ids: list[str], ownership: dict[str, OwnershipProjection]) -> float:
    """Total cumulative ownership of a lineup (sum of individual %s)."""
    return sum(ownership[pid].projected_ownership for pid in lineup_player_ids if pid in ownership)
