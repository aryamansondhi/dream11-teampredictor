"""
Late News & "Do Not Pick" (DNP) Flag System.

Automated pre-lock alert system that flags players for exclusion:

  1. Fitness doubts / passed late fitness tests
  2. Workload-managed pacers (likely to bowl only 1-2 overs)
  3. "Trap Players" — high ownership, low ceiling, poor tactical matchup

Flags are consumed by the optimizer: excluded players get x_i = 0.

In production, this module hooks into:
  - The live API's injury feed
  - Social media / team press conference NLP parser
  - Workload management heuristics (back-to-back games, long travel)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from src.data.models import Player, Role

log = logging.getLogger(__name__)


class DNPReason(str, Enum):
    FITNESS_DOUBT = "fitness_doubt"
    WORKLOAD_MANAGED = "workload_managed"
    TRAP_PLAYER = "trap_player"
    LATE_EXCLUSION = "late_exclusion"


@dataclass
class PlayerFlag:
    player_id: str
    reason: DNPReason
    description: str
    hard_exclude: bool = True   # if True → force x_i = 0 in solver


class LateNewsProcessor:
    """
    Maintains a registry of player flags and provides exclusion lists
    to the optimizer.
    """

    def __init__(self) -> None:
        self._flags: dict[str, list[PlayerFlag]] = {}

    def add_flag(self, flag: PlayerFlag) -> None:
        self._flags.setdefault(flag.player_id, []).append(flag)
        log.info("DNP flag added: %s — %s", flag.player_id, flag.reason.value)

    def flag_from_api_event(self, player_id: str, event_type: str, detail: str = "") -> None:
        """Parse an API/webhook injury event and add the appropriate flag."""
        reason_map = {
            "injury":           DNPReason.FITNESS_DOUBT,
            "fitness_doubt":    DNPReason.FITNESS_DOUBT,
            "workload":         DNPReason.WORKLOAD_MANAGED,
            "rested":           DNPReason.WORKLOAD_MANAGED,
            "late_exclusion":   DNPReason.LATE_EXCLUSION,
        }
        reason = reason_map.get(event_type.lower(), DNPReason.FITNESS_DOUBT)
        self.add_flag(PlayerFlag(player_id=player_id, reason=reason, description=detail))

    def detect_trap_players(
        self,
        players: list[Player],
        ownership: dict,   # {player_id -> OwnershipProjection}
        ceiling: dict,     # {player_id -> 90th pct score}
    ) -> None:
        """
        Auto-flag trap players: high ownership but ceiling < median of pool.
        """
        ceilings = list(ceiling.values())
        if not ceilings:
            return
        median_ceil = sorted(ceilings)[len(ceilings) // 2]

        for p in players:
            ow = ownership.get(p.id)
            ceil = ceiling.get(p.id, 0)
            if ow and ow.projected_ownership > 35.0 and ceil < median_ceil * 0.8:
                self.add_flag(PlayerFlag(
                    player_id=p.id,
                    reason=DNPReason.TRAP_PLAYER,
                    description=f"High ownership ({ow.projected_ownership:.0f}%) but ceiling ({ceil:.0f}) below median",
                    hard_exclude=False,   # soft exclusion — optimizer can override
                ))

    def get_hard_exclusions(self) -> list[str]:
        """Player IDs that must be excluded from all lineups."""
        return [
            pid for pid, flags in self._flags.items()
            if any(f.hard_exclude for f in flags)
        ]

    def get_soft_exclusions(self) -> list[str]:
        """Player IDs that should be deprioritised (not hard excluded)."""
        hard = set(self.get_hard_exclusions())
        return [
            pid for pid, flags in self._flags.items()
            if pid not in hard and flags
        ]

    def get_all_flags(self) -> dict[str, list[PlayerFlag]]:
        return dict(self._flags)

    def summary(self) -> str:
        lines = []
        for pid, flags in self._flags.items():
            for f in flags:
                excl = "[HARD]" if f.hard_exclude else "[SOFT]"
                lines.append(f"  {pid} {excl} {f.reason.value}: {f.description}")
        return "\n".join(lines) if lines else "No flags."
