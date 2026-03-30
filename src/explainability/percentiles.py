"""
Percentile Distribution Outputs.

Instead of returning a single expected score, the engine computes
the full spectrum for every player from the Monte Carlo sample matrix:

  - Floor      (10th percentile)
  - Median     (50th percentile)
  - Ceiling    (90th percentile)
  - Bust prob  P(score < 20 pts)

Also computes 85th percentile for GPP captaincy decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BUST_THRESHOLD = 20.0


@dataclass
class PlayerPercentiles:
    player_id: str
    floor_p10: float
    median_p50: float
    ceiling_p90: float
    ceiling_p85: float
    bust_probability: float     # P(score < BUST_THRESHOLD)


def compute_percentiles(
    all_scores: np.ndarray,         # shape (n_iterations, n_players)
    player_ids: list[str],
) -> dict[str, PlayerPercentiles]:
    """
    Compute percentile distributions from the full Monte Carlo score matrix.

    Returns {player_id -> PlayerPercentiles}.
    """
    n_iter, n_players = all_scores.shape
    assert len(player_ids) == n_players

    result = {}
    for i, pid in enumerate(player_ids):
        col = all_scores[:, i]
        result[pid] = PlayerPercentiles(
            player_id=pid,
            floor_p10=float(np.percentile(col, 10)),
            median_p50=float(np.percentile(col, 50)),
            ceiling_p90=float(np.percentile(col, 90)),
            ceiling_p85=float(np.percentile(col, 85)),
            bust_probability=float((col < BUST_THRESHOLD).mean()),
        )

    return result


def percentile_arrays(
    percentiles: dict[str, PlayerPercentiles],
    players,   # list[Player] in order
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract aligned (floor, median, ceiling) numpy arrays in player order.
    """
    floor = np.array([percentiles[p.id].floor_p10 for p in players])
    median = np.array([percentiles[p.id].median_p50 for p in players])
    ceiling = np.array([percentiles[p.id].ceiling_p90 for p in players])
    return floor, median, ceiling
