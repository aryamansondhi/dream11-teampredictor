"""
Explainability Log — Reason Codes.

For every player drafted by the solver, appends a structured JSON reason code:

  {
    "player_id": "...",
    "name": "...",
    "is_captain": bool,
    "is_vc": bool,
    "reasons": [
      "Projected 3 death overs — wicket multiplier 1.8×",
      "8% ownership leverage (ceiling 72 pts, owned 8%)",
      "Opponent's top-4 averages 18 vs pace — bowler ELO advantage"
    ],
    "scores": {
      "mu": 45.2,
      "floor": 18.0,
      "ceiling": 72.0,
      "bust_pct": 12.3,
      "ownership": 8.0
    }
  }

This module assembles reason codes from all upstream computations.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict

import numpy as np

from src.data.models import Player, Role
from src.explainability.percentiles import PlayerPercentiles
from src.game_theory.ownership import OwnershipProjection
from src.optimizer.solver import LineupResult

log = logging.getLogger(__name__)


@dataclass
class PlayerReasonCode:
    player_id: str
    name: str
    is_captain: bool
    is_vc: bool
    reasons: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)


class ExplainabilityLogger:
    """
    Assembles human-readable reason codes for a lineup.
    """

    def explain(
        self,
        lineup: LineupResult,
        players: list[Player],
        mu: np.ndarray,
        percentiles: dict[str, PlayerPercentiles],
        ownership: dict[str, OwnershipProjection],
        overs_allocation: dict | None = None,   # {player_id -> BowlerAllocation}
        venue_adjustments: dict | None = None,  # {player_id -> VenueAdjustment}
        dnp_flags: dict | None = None,
    ) -> list[PlayerReasonCode]:
        """
        Build reason codes for each player in the lineup.
        """
        player_map = {p.id: p for p in players}
        idx_map = {p.id: i for i, p in enumerate(players)}

        reason_codes = []
        for p in lineup.players:
            i = idx_map.get(p.id, -1)
            perc = percentiles.get(p.id)
            ow = ownership.get(p.id)
            alloc = (overs_allocation or {}).get(p.id)
            venue = (venue_adjustments or {}).get(p.id)

            reasons = []

            # ── Ceiling reason ────────────────────────────────────────
            if perc:
                reasons.append(
                    f"Ceiling: {perc.ceiling_p90:.0f} pts (90th pct), "
                    f"Floor: {perc.floor_p10:.0f} pts, "
                    f"Bust: {perc.bust_probability*100:.0f}%"
                )

            # ── Ownership leverage ────────────────────────────────────
            if ow:
                reasons.append(
                    f"Ownership: {ow.projected_ownership:.0f}% — "
                    f"Leverage score: {ow.leverage_score:.1f}"
                )
                if ow.is_contrarian:
                    reasons.append("Contrarian pick (<10% ownership) — GPP differentiator")
                if ow.is_chalk:
                    reasons.append("Chalk player (>40% ownership) — floor-safe selection")

            # ── Bowling / death overs reason ──────────────────────────
            if alloc and p.role in (Role.BOWL, Role.AR):
                death_exp = alloc.phase_dist.get("death", 0.0)
                if death_exp >= 1.5:
                    reasons.append(
                        f"Death specialist: ~{death_exp:.1f} death overs expected — "
                        f"wicket multiplier {alloc.death_multiplier:.2f}×"
                    )
                reasons.append(
                    f"Expected overs: {alloc.expected_overs:.1f} total"
                )

            # ── Venue / toss adjustment ───────────────────────────────
            if venue and abs(venue.composite - 1.0) > 0.05:
                reasons.append(
                    f"Venue adjustment: {venue.composite:.2f}× "
                    f"(dew={venue.dew_factor:.2f}, boundary={venue.boundary_factor:.2f})"
                )

            # ── ELO matchup edge ──────────────────────────────────────
            if i >= 0:
                if p.role in (Role.BAT, Role.WK) and p.elo_vs_pace > 1050:
                    reasons.append(
                        f"Above-average ELO vs pace: {p.elo_vs_pace:.0f} "
                        f"(+{p.elo_vs_pace - 1000:.0f} above baseline)"
                    )
                if p.role in (Role.BOWL, Role.AR) and p.bowl_elo_vs_rhb > 1050:
                    reasons.append(
                        f"Strong bowling ELO vs RHB: {p.bowl_elo_vs_rhb:.0f}"
                    )

            # ── Recent form ───────────────────────────────────────────
            if p.recent_form_ewma > 0:
                reasons.append(f"Recent form (EWMA): {p.recent_form_ewma:.1f} pts")

            # ── Captain/VC logic ──────────────────────────────────────
            is_cap = p.id == lineup.captain.id
            is_vc = p.id == lineup.vice_captain.id
            if is_cap:
                reasons.append("Selected as Captain (2× multiplier)")
            if is_vc:
                reasons.append("Selected as Vice-Captain (1.5× multiplier)")

            scores = {}
            if i >= 0:
                scores["mu"] = round(float(mu[i]), 1)
            if perc:
                scores.update({
                    "floor": round(perc.floor_p10, 1),
                    "median": round(perc.median_p50, 1),
                    "ceiling": round(perc.ceiling_p90, 1),
                    "bust_pct": round(perc.bust_probability * 100, 1),
                })
            if ow:
                scores["ownership"] = round(ow.projected_ownership, 1)

            reason_codes.append(PlayerReasonCode(
                player_id=p.id,
                name=p.name,
                is_captain=is_cap,
                is_vc=is_vc,
                reasons=reasons,
                scores=scores,
            ))

        return reason_codes

    def to_json(self, reason_codes: list[PlayerReasonCode]) -> str:
        return json.dumps([asdict(rc) for rc in reason_codes], indent=2)
