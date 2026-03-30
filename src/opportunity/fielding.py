"""
Fielding & Positional Points Model.

Estimates expected fielding fantasy points for each player:
  - Wicketkeeper: catches + stumpings (correlated with spin overs)
  - Outfielders: catches at specific positions (hotspots by phase)
  - Run-out probability: historical direct-hit involvement rates

Output: per-player expected fielding bonus (added to base mu).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.data.models import Player, Role, VenuePrior

log = logging.getLogger(__name__)

# Dream11 fielding points
CATCH_PTS = 8
STUMPING_PTS = 12
RUNOUT_DIRECT_PTS = 12
RUNOUT_INDIRECT_PTS = 6

# Baseline rates (per match, derived from IPL historical data)
WK_CATCH_RATE = 1.2        # avg catches per match for WK
WK_STUMPING_RATE = 0.4     # avg stumpings
FIELD_CATCH_RATE = 0.35    # avg catches for outfielder
RUNOUT_RATE = 0.08         # P(involved in any run-out per match)


@dataclass
class FieldingExpectation:
    player_id: str
    expected_catches: float
    expected_stumpings: float
    expected_runout_pts: float
    total_fielding_pts: float


class FieldingModel:
    """
    Computes expected fielding fantasy points for each player.

    WK projections scale with spin overs (more spin → more stumpings).
    Outfield projections scale with player mobility (proxied by role / order).
    """

    def compute(
        self,
        players: list[Player],
        venue_prior: VenuePrior,
        spin_overs_expected: float = 8.0,
    ) -> dict[str, FieldingExpectation]:
        result = {}
        for p in players:
            exp = self._player_fielding(p, venue_prior, spin_overs_expected)
            result[p.id] = exp
        return result

    def _player_fielding(
        self,
        player: Player,
        venue_prior: VenuePrior,
        spin_overs: float,
    ) -> FieldingExpectation:
        if player.role == Role.WK:
            # WK stumpings scale with spin overs
            stumping_rate = WK_STUMPING_RATE * (spin_overs / 8.0)
            catch_rate = WK_CATCH_RATE
        elif player.role in (Role.BOWL, Role.AR):
            # Bowlers are often in hotspot positions
            catch_rate = FIELD_CATCH_RATE * 1.2
            stumping_rate = 0.0
        else:
            catch_rate = FIELD_CATCH_RATE * 0.8
            stumping_rate = 0.0

        runout_pts = RUNOUT_RATE * (RUNOUT_DIRECT_PTS * 0.3 + RUNOUT_INDIRECT_PTS * 0.7)

        total = (
            catch_rate * CATCH_PTS
            + stumping_rate * STUMPING_PTS
            + runout_pts
        )

        return FieldingExpectation(
            player_id=player.id,
            expected_catches=catch_rate,
            expected_stumpings=stumping_rate,
            expected_runout_pts=runout_pts,
            total_fielding_pts=total,
        )


def apply_fielding_bonus(mu: np.ndarray, players: list[Player], fielding: dict[str, FieldingExpectation]) -> np.ndarray:
    """Add fielding expectation bonus to the mu vector (returns copy)."""
    result = mu.copy()
    for i, p in enumerate(players):
        exp = fielding.get(p.id)
        if exp:
            result[i] += exp.total_fielding_pts
    return result
