"""
Impact Player & Substitute Logic (IPL-specific).

Calculates P_Subbed_In and P_Subbed_Out for each player based on:
  - Whether the team bats first or second
  - Player role (specialist batter subbed out if team bats first)
  - Batting depth and bowling requirements

The model adjusts the player's effective expected fantasy score:
  adjusted_mu = P_plays * (base_mu + sub_bonus * P_Subbed_In)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.data.models import Player, Role, MatchContext

log = logging.getLogger(__name__)


@dataclass
class ImpactPlayerAdjustment:
    player_id: str
    p_plays: float              # P(player is active when they could contribute)
    p_subbed_in: float          # P(used as Impact Player substitute coming in)
    p_subbed_out: float         # P(subbed out, reducing 2nd-innings contribution)
    adjusted_mu_factor: float   # multiply base mu by this


class ImpactPlayerModel:
    """
    Adjusts fantasy score expectations for IPL Impact Player substitution rule.

    Toss context determines roles of likely substitutes:
      - Batting first: teams sub OUT specialist bowlers to add a bat in 2nd innings
        (reduces 2nd innings bowling projections for the batting team's spare bowlers)
      - Fielding first: teams sub IN a bowler after seeing the target
        (reduces batting projections for specialist batters on the bowling team)
    """

    def compute(self, context: MatchContext) -> dict[str, ImpactPlayerAdjustment]:
        adjustments = {}
        batting_first = context.toss_winner if context.toss_decision == "bat" else (
            context.team_b if context.toss_winner == context.team_a else context.team_a
        )
        bowling_first = context.team_b if batting_first == context.team_a else context.team_a

        for p in context.players:
            adj = self._compute_player(p, batting_first, bowling_first)
            adjustments[p.id] = adj

        return adjustments

    def _compute_player(
        self,
        player: Player,
        batting_first: str,
        bowling_first: str,
    ) -> ImpactPlayerAdjustment:
        role = player.role

        if player.team == batting_first:
            # Their team bats 1st. Specialist batters safe; spare bowlers at risk
            if role == Role.BOWL:
                p_subbed_out = 0.25     # moderate risk of being replaced by a bat
                p_subbed_in = 0.0
                factor = 1.0 - 0.25 * p_subbed_out
            elif role == Role.BAT and (player.batting_order or 99) >= 8:
                # Low-order batter unlikely to bat; could be sub candidate
                p_subbed_in = 0.35
                p_subbed_out = 0.0
                factor = 1.0 + 0.15 * p_subbed_in
            else:
                p_subbed_in = 0.0
                p_subbed_out = 0.0
                factor = 1.0
        else:
            # Their team bowls 1st. They want an extra bowler.
            if role == Role.BAT and (player.batting_order or 99) >= 7:
                p_subbed_out = 0.30     # tail-end bat subbed for bowler
                p_subbed_in = 0.0
                factor = 1.0 - 0.25 * p_subbed_out
            elif role == Role.BOWL and (player.bowling_order or 99) >= 5:
                p_subbed_in = 0.30
                p_subbed_out = 0.0
                factor = 1.0 + 0.10 * p_subbed_in
            else:
                p_subbed_in = 0.0
                p_subbed_out = 0.0
                factor = 1.0

        return ImpactPlayerAdjustment(
            player_id=player.id,
            p_plays=1.0 - p_subbed_out,
            p_subbed_in=p_subbed_in,
            p_subbed_out=p_subbed_out,
            adjusted_mu_factor=max(0.4, factor),
        )


def apply_impact_adjustments(mu: np.ndarray, players: list[Player], adjustments: dict[str, ImpactPlayerAdjustment]) -> np.ndarray:
    """Apply impact player factors to the mu vector in-place (returns copy)."""
    adjusted = mu.copy()
    for i, p in enumerate(players):
        adj = adjustments.get(p.id)
        if adj:
            adjusted[i] *= adj.adjusted_mu_factor
    return adjusted
