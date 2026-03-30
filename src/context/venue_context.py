"""
Venue Micro-Splits & Toss Transformation.

Adjusts player ELOs and mu values based on hyper-specific match conditions:
  - Day vs. Night matches (dew effect on 2nd innings)
  - 1st vs. 2nd innings batting average differentials
  - Boundary size disparities (shorter square → sweep batters favoured)
  - Toss effect: wrist-spinner value drops ~40% bowling 2nd under heavy dew

Produces a VenueAdjustment per player that multiplicatively modifies mu.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from src.data.models import Player, Role, MatchContext, VenuePrior

log = logging.getLogger(__name__)


@dataclass
class VenueAdjustment:
    player_id: str
    dew_factor: float = 1.0         # <1 for spinners bowling 2nd at dew-prone venues
    innings_factor: float = 1.0     # 1st vs 2nd innings advantage
    boundary_factor: float = 1.0    # smaller boundaries → higher boundary scoring
    toss_factor: float = 1.0        # combined toss transformation
    composite: float = 1.0          # product of all factors


class VenueContextModel:
    """
    Computes venue and toss context adjustments for each player.

    Venue metadata (passed via VenuePrior extensions or a lookup dict)
    determines the magnitude of each adjustment.
    """

    # Venue characteristics requiring additional data (production: DB lookup)
    DEW_PRONE_VENUES = {"wankhede", "eden_gardens", "m_chinnaswamy", "rajiv_gandhi"}
    SMALL_BOUNDARY_VENUES = {"m_chinnaswamy", "holkar_stadium"}

    def __init__(self, is_day_night: bool = True) -> None:
        self.is_day_night = is_day_night

    def compute(self, context: MatchContext) -> dict[str, VenueAdjustment]:
        venue = context.venue_id.lower()
        is_dew = self.is_day_night and venue in self.DEW_PRONE_VENUES
        is_small = venue in self.SMALL_BOUNDARY_VENUES

        batting_first = (
            context.toss_winner if context.toss_decision == "bat"
            else (context.team_b if context.toss_winner == context.team_a else context.team_a)
        )
        bowling_first = context.team_b if batting_first == context.team_a else context.team_a

        result = {}
        for p in context.players:
            adj = self._compute_player(p, batting_first, bowling_first, is_dew, is_small, context.venue_prior)
            result[p.id] = adj
        return result

    def _compute_player(
        self,
        player: Player,
        batting_first: str,
        bowling_first: str,
        is_dew: bool,
        is_small: bool,
        prior: VenuePrior,
    ) -> VenueAdjustment:

        # ── Innings factor ─────────────────────────────────────────────
        # 2nd innings batters at higher-scoring venues may have easier chase
        if player.team == bowling_first:
            # Chasing team — slight advantage at small venues
            innings_factor = 1.05 if is_small else 1.0
        else:
            innings_factor = 0.98 if is_small else 1.0

        # ── Dew factor ─────────────────────────────────────────────────
        dew_factor = 1.0
        if is_dew:
            if player.role == Role.BOWL and player.team == bowling_first:
                # Spinners bowling 2nd under dew: significant reduction
                dew_factor = 0.60
            elif player.role == Role.BAT and player.team == bowling_first:
                # Batters chasing under dew: easier
                dew_factor = 1.10

        # ── Boundary factor ────────────────────────────────────────────
        boundary_factor = 1.0
        if is_small:
            if player.role in (Role.BAT, Role.WK):
                boundary_factor = 1.12
            elif player.role == Role.AR:
                boundary_factor = 1.08

        # ── Composite ──────────────────────────────────────────────────
        composite = dew_factor * innings_factor * boundary_factor

        return VenueAdjustment(
            player_id=player.id,
            dew_factor=dew_factor,
            innings_factor=innings_factor,
            boundary_factor=boundary_factor,
            toss_factor=dew_factor * innings_factor,
            composite=composite,
        )


def apply_venue_adjustments(mu: np.ndarray, players: list[Player], adjustments: dict[str, VenueAdjustment]) -> np.ndarray:
    result = mu.copy()
    for i, p in enumerate(players):
        adj = adjustments.get(p.id)
        if adj:
            result[i] *= adj.composite
    return result
