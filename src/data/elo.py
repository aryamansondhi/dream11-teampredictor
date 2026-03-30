"""
ELO rating system for batter vs. bowler matchups.

Two separate ELO tracks per player:
  - Batter ELO vs pace / vs spin
  - Bowler ELO vs RHB / vs LHB

K-factor follows a decay schedule: higher early in career, lower later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

DEFAULT_ELO = 1000.0
K_BASE = 32.0
K_MIN = 8.0
K_DECAY_MATCHES = 50      # after 50 matches K asymptotes toward K_MIN


def _k_factor(n_matches: int) -> float:
    """Decaying K-factor: high early, low for established players."""
    return K_MIN + (K_BASE - K_MIN) * math.exp(-n_matches / K_DECAY_MATCHES)


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


@dataclass
class PlayerELO:
    player_id: str
    # Batting ELO by bowler type
    bat_vs_pace: float = DEFAULT_ELO
    bat_vs_spin: float = DEFAULT_ELO
    # Bowling ELO by batter handedness
    bowl_vs_rhb: float = DEFAULT_ELO
    bowl_vs_lhb: float = DEFAULT_ELO
    # Match counts for K-factor decay
    n_bat_vs_pace: int = 0
    n_bat_vs_spin: int = 0
    n_bowl_vs_rhb: int = 0
    n_bowl_vs_lhb: int = 0


class ELOSystem:
    """
    Maintains ELO ratings for all known players.

    Usage
    -----
    elo = ELOSystem()
    elo.update_delivery(batter_id, bowler_type, bowler_id, batter_hand, outcome_runs, is_wicket)
    rating = elo.get(player_id).bat_vs_pace
    """

    def __init__(self) -> None:
        self._ratings: dict[str, PlayerELO] = {}

    def _get_or_create(self, player_id: str) -> PlayerELO:
        if player_id not in self._ratings:
            self._ratings[player_id] = PlayerELO(player_id=player_id)
        return self._ratings[player_id]

    def get(self, player_id: str) -> PlayerELO:
        return self._get_or_create(player_id)

    def update_delivery(
        self,
        batter_id: str,
        bowler_id: str,
        bowler_type: Literal["pace", "spin"],
        batter_hand: Literal["RHB", "LHB"],
        batter_runs: int,
        is_wicket: bool,
    ) -> None:
        """
        Update ELO after a single delivery.

        Batter wins if they score ≥ 2 runs on that ball.
        Bowler wins if it's a wicket or a dot ball.
        """
        batter = self._get_or_create(batter_id)
        bowler = self._get_or_create(bowler_id)

        if bowler_type == "pace":
            b_elo = batter.bat_vs_pace
            bo_elo = bowler.bowl_vs_rhb if batter_hand == "RHB" else bowler.bowl_vs_lhb
            b_n = batter.n_bat_vs_pace
            bo_n = batter.n_bat_vs_pace  # proxy
        else:
            b_elo = batter.bat_vs_spin
            bo_elo = bowler.bowl_vs_rhb if batter_hand == "RHB" else bowler.bowl_vs_lhb
            b_n = batter.n_bat_vs_spin
            bo_n = batter.n_bat_vs_spin

        # Outcome: batter scores 1 if ≥2 runs, 0 if wicket, 0.5 otherwise
        if is_wicket:
            batter_score = 0.0
        elif batter_runs >= 2:
            batter_score = 1.0
        else:
            batter_score = 0.5

        bowler_score = 1.0 - batter_score

        e_bat = _expected(b_elo, bo_elo)
        e_bow = 1.0 - e_bat

        k_bat = _k_factor(b_n)
        k_bow = _k_factor(bo_n)

        new_b = b_elo + k_bat * (batter_score - e_bat)
        new_bo = bo_elo + k_bow * (bowler_score - e_bow)

        if bowler_type == "pace":
            batter.bat_vs_pace = new_b
            batter.n_bat_vs_pace += 1
        else:
            batter.bat_vs_spin = new_b
            batter.n_bat_vs_spin += 1

        if batter_hand == "RHB":
            bowler.bowl_vs_rhb = new_bo
            bowler.n_bowl_vs_rhb += 1
        else:
            bowler.bowl_vs_lhb = new_bo
            bowler.n_bowl_vs_lhb += 1

    def train_on_deliveries(self, deliveries, bowler_types: dict[str, str], batter_hands: dict[str, str]) -> None:
        """
        Bulk-train on a delivery DataFrame from cricsheet_loader.

        bowler_types: {player_name -> "pace"|"spin"}
        batter_hands: {player_name -> "RHB"|"LHB"}
        """
        for _, row in deliveries.iterrows():
            batter = row["batter"]
            bowler = row["bowler"]
            btype = bowler_types.get(bowler, "pace")
            bhand = batter_hands.get(batter, "RHB")
            self.update_delivery(
                batter_id=batter,
                bowler_id=bowler,
                bowler_type=btype,
                batter_hand=bhand,
                batter_runs=int(row["batter_runs"]),
                is_wicket=bool(row["is_wicket"]),
            )
