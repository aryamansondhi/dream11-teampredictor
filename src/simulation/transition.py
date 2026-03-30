"""
Transition matrix builder.

Produces per-matchup delivery outcome probabilities by weighting:
  1. Global phase priors (from Cricsheet historical data)
  2. Batter ELO modifier (higher ELO → higher run probabilities)
  3. Bowler ELO modifier (higher bowling ELO → higher wicket probability)
  4. Venue prior adjustments
"""
from __future__ import annotations

import numpy as np

from src.data.models import Phase, VenuePrior
from src.data.elo import PlayerELO

# Canonical outcome ordering for numpy arrays
OUTCOMES = ["0", "1", "2", "3", "4", "6", "W"]
N_OUTCOMES = len(OUTCOMES)
OUTCOME_IDX = {o: i for i, o in enumerate(OUTCOMES)}

# Default T20 priors (used when historical data is unavailable)
_DEFAULT_PRIORS: dict[str, dict[str, float]] = {
    Phase.POWERPLAY.value: {"0": 0.35, "1": 0.30, "2": 0.08, "3": 0.01, "4": 0.14, "6": 0.06, "W": 0.06},
    Phase.MIDDLE.value:    {"0": 0.38, "1": 0.32, "2": 0.08, "3": 0.01, "4": 0.10, "6": 0.05, "W": 0.06},
    Phase.DEATH.value:     {"0": 0.30, "1": 0.27, "2": 0.07, "3": 0.01, "4": 0.13, "6": 0.10, "W": 0.12},
}


def _dict_to_vec(prob_dict: dict[str, float]) -> np.ndarray:
    vec = np.zeros(N_OUTCOMES)
    for outcome, p in prob_dict.items():
        idx = OUTCOME_IDX.get(str(outcome))
        if idx is not None:
            vec[idx] = p
    # Normalise in case of rounding
    total = vec.sum()
    if total > 0:
        vec /= total
    return vec


def build_phase_priors(historical_matrix: dict | None = None) -> dict[str, np.ndarray]:
    """
    Convert a historical transition matrix dict → {phase: probability_vector}.
    Falls back to defaults for any missing phase.
    """
    result = {}
    for phase in [Phase.POWERPLAY.value, Phase.MIDDLE.value, Phase.DEATH.value]:
        src = (historical_matrix or {}).get(phase) or _DEFAULT_PRIORS[phase]
        result[phase] = _dict_to_vec(src)
    return result


def elo_batter_modifier(bat_elo: float, default_elo: float = 1000.0) -> np.ndarray:
    """
    Returns a multiplicative modifier vector for each outcome.

    Batter above average (ELO > 1000):
      - Slightly increases 4/6 probability
      - Slightly decreases wicket probability

    Returns a vector of multipliers (length N_OUTCOMES) to be applied
    element-wise and then renormalised.
    """
    delta = (bat_elo - default_elo) / 400.0   # ≈ −0.75 … +0.75
    mods = np.ones(N_OUTCOMES)
    # Boundary bonuses
    mods[OUTCOME_IDX["4"]] = 1.0 + 0.3 * delta
    mods[OUTCOME_IDX["6"]] = 1.0 + 0.4 * delta
    # Scoring bonuses (2, 3)
    mods[OUTCOME_IDX["2"]] = 1.0 + 0.15 * delta
    mods[OUTCOME_IDX["3"]] = 1.0 + 0.10 * delta
    # Wicket reduction
    mods[OUTCOME_IDX["W"]] = max(0.2, 1.0 - 0.35 * delta)
    return np.clip(mods, 0.1, 3.0)


def elo_bowler_modifier(bowl_elo: float, default_elo: float = 1000.0) -> np.ndarray:
    """
    Modifier for bowler ELO: strong bowlers increase W probability,
    reduce boundaries.
    """
    delta = (bowl_elo - default_elo) / 400.0
    mods = np.ones(N_OUTCOMES)
    mods[OUTCOME_IDX["W"]] = max(0.2, 1.0 + 0.4 * delta)
    mods[OUTCOME_IDX["4"]] = max(0.1, 1.0 - 0.25 * delta)
    mods[OUTCOME_IDX["6"]] = max(0.1, 1.0 - 0.30 * delta)
    mods[OUTCOME_IDX["0"]] = 1.0 + 0.20 * delta  # more dots
    return np.clip(mods, 0.1, 3.0)


def matchup_probabilities(
    phase: Phase,
    bat_elo: float,
    bowl_elo: float,
    phase_priors: dict[str, np.ndarray],
    bowler_type: str = "pace",
) -> np.ndarray:
    """
    Compute the delivery outcome probability vector for a specific
    batter–bowler matchup in a given phase.

    Returns a normalised probability vector of length N_OUTCOMES.
    """
    base = phase_priors[phase.value].copy()
    base *= elo_batter_modifier(bat_elo)
    base *= elo_bowler_modifier(bowl_elo)
    base = np.clip(base, 0, None)
    base /= base.sum()
    return base
