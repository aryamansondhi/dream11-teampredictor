"""
Overs Allocation & Phase Engine.

For each bowler in the playing XI, predicts the probability distribution
over overs bowled (0, 1, 2, 3, 4) per phase (powerplay, middle, death).

Output per bowler:
    {
      "total_overs_dist": [p0, p1, p2, p3, p4],   # P(bowls 0..4 overs)
      "phase_dist": {
            "powerplay": float,   # expected overs in powerplay
            "middle":    float,
            "death":     float,
      },
      "death_specialist": bool,
      "expected_overs": float,
    }

A bowler with high P_Death receives an exponential wicket multiplier in
the Monte Carlo simulator — handled via the `death_multiplier` returned here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from src.data.models import Player, Role

log = logging.getLogger(__name__)

MAX_OVERS = 4
DEATH_WICKET_MULTIPLIER_BASE = 1.5   # per death over above 1


@dataclass
class BowlerAllocation:
    player_id: str
    total_overs_dist: np.ndarray           # shape (5,) — P(bowls 0..4)
    phase_dist: dict[str, float]
    expected_overs: float
    death_multiplier: float                # applied to wicket probability in simulation
    death_specialist: bool


class OversAllocationEngine:
    """
    Rule-based overs allocation predictor (upgradeable to ML).

    Uses bowling role, bowling order, and available bowlers to assign
    realistic overs distributions.
    """

    def predict(self, bowlers: list[Player], total_overs: int = 20) -> dict[str, BowlerAllocation]:
        """
        Predict allocation for all bowlers.

        Returns {player_id -> BowlerAllocation}.
        """
        if not bowlers:
            return {}

        n = len(bowlers)
        allocations: dict[str, BowlerAllocation] = {}

        # Sort by bowling order
        sorted_bowlers = sorted(
            bowlers, key=lambda b: b.bowling_order if b.bowling_order is not None else 99
        )

        # Assign expected overs: primary bowlers (order 1-3) get 4 overs,
        # secondary (4-5) get 3, part-timers get ≤ 2
        for b in sorted_bowlers:
            order = b.bowling_order if b.bowling_order is not None else 99

            if order <= 2:
                exp = 4.0
            elif order <= 4:
                exp = 3.5
            elif order <= 6:
                exp = 2.5
            else:
                exp = 1.0

            dist = self._overs_distribution(exp)
            phase = self._phase_distribution(b, order)

            # Death specialist: bowler expected to bowl ≥ 2 death overs
            death_exp = phase.get("death", 0.0)
            is_death = death_exp >= 1.5
            multiplier = 1.0 + DEATH_WICKET_MULTIPLIER_BASE * max(0, death_exp - 1.0)

            allocations[b.id] = BowlerAllocation(
                player_id=b.id,
                total_overs_dist=dist,
                phase_dist=phase,
                expected_overs=exp,
                death_multiplier=multiplier,
                death_specialist=is_death,
            )

        return allocations

    def _overs_distribution(self, expected: float) -> np.ndarray:
        """
        Generate a probability vector over [0,1,2,3,4] overs centred
        near *expected* with Gaussian spread.
        """
        overs = np.arange(5)
        raw = np.exp(-0.5 * ((overs - expected) / 1.0) ** 2)
        raw /= raw.sum()
        return raw

    def _phase_distribution(self, bowler: Player, order: int) -> dict[str, float]:
        """
        Heuristic phase assignment:
          - Primary pacer (order 1): heavy powerplay + death
          - Spinner (proxied by AR/high order): middle heavy
          - Death specialist (order 2-3): heavy death
        """
        role = bowler.role

        if order == 1:
            return {"powerplay": 2.0, "middle": 1.0, "death": 1.5}
        elif order == 2:
            return {"powerplay": 1.0, "middle": 1.0, "death": 2.0}
        elif order == 3:
            return {"powerplay": 0.5, "middle": 1.5, "death": 1.5}
        elif role == Role.AR:
            return {"powerplay": 0.5, "middle": 2.0, "death": 0.5}
        else:
            return {"powerplay": 0.0, "middle": 2.5, "death": 0.5}
