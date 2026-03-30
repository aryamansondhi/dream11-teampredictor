"""
Team-Level Game Script Scenarios.

Forces Monte Carlo to run across distinct "buckets" rather than a
uniform distribution:

  1. Top-Order Collapse        → boosts middle-order + opposing powerplay pacers
  2. Flat Track Shootout       → boosts top-4 batters, punishes spinners
  3. Low-Scoring Spin Choke   → boosts all spinners and WKs

Each script adjusts the transition matrix and ELO modifier weights before
the simulation runs. The composite mu is a probability-weighted average
across all scripts.

Script probabilities are venue-prior-informed (e.g., low-scoring venues
raise P(Spin Choke)).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from src.data.models import Player, Role, VenuePrior
from src.simulation.transition import build_phase_priors, OUTCOMES, N_OUTCOMES, OUTCOME_IDX

log = logging.getLogger(__name__)


@dataclass
class GameScript:
    name: str
    probability: float          # prior P(this script plays out)
    transition_modifier: dict   # {phase: {outcome: multiplier}}
    mu_role_modifier: dict      # {Role: multiplier on expected score}


def build_game_scripts(venue_prior: VenuePrior) -> list[GameScript]:
    """
    Build the set of game scripts weighted by venue characteristics.

    High pace wicket% → collapse more likely.
    High average score → shootout more likely.
    High spin wicket% → spin choke more likely.
    """
    p_collapse = 0.20 + 0.15 * venue_prior.pace_wicket_pct
    p_choke = 0.15 + 0.20 * venue_prior.spin_wicket_pct
    p_shootout = max(0.05, 1.0 - p_collapse - p_choke)

    # Normalise
    total = p_collapse + p_choke + p_shootout
    p_collapse /= total
    p_choke /= total
    p_shootout /= total

    scripts = [
        GameScript(
            name="top_order_collapse",
            probability=p_collapse,
            transition_modifier={
                "powerplay": {"W": 2.0, "0": 1.3, "4": 0.7, "6": 0.5},
                "middle":    {"W": 1.5, "4": 0.8},
                "death":     {},
            },
            mu_role_modifier={
                Role.BAT:  0.7,     # openers hurt
                Role.AR:   1.2,     # middle-order anchors benefit
                Role.BOWL: 1.3,     # powerplay pacers benefit
                Role.WK:   1.0,
            },
        ),
        GameScript(
            name="flat_track_shootout",
            probability=p_shootout,
            transition_modifier={
                "powerplay": {"4": 1.5, "6": 1.4, "W": 0.5, "0": 0.7},
                "middle":    {"4": 1.3, "6": 1.3, "W": 0.6},
                "death":     {"6": 1.4, "4": 1.2, "W": 0.7},
            },
            mu_role_modifier={
                Role.BAT:  1.35,
                Role.AR:   1.15,
                Role.BOWL: 0.60,
                Role.WK:   1.20,
            },
        ),
        GameScript(
            name="spin_choke",
            probability=p_choke,
            transition_modifier={
                "middle":    {"W": 1.8, "0": 1.4, "4": 0.6, "6": 0.4},
                "powerplay": {"W": 1.2},
                "death":     {"W": 1.3},
            },
            mu_role_modifier={
                Role.BAT:  0.75,
                Role.AR:   1.25,    # spin AR benefits
                Role.BOWL: 1.40,    # spinners benefit hugely
                Role.WK:   1.30,    # more stumpings
            },
        ),
    ]
    return scripts


def apply_script_modifier(
    base_priors: dict[str, np.ndarray],
    script: GameScript,
) -> dict[str, np.ndarray]:
    """
    Return a new phase_priors dict with the game script's transition modifiers applied.
    """
    from src.simulation.transition import _dict_to_vec
    modified = {}
    for phase, vec in base_priors.items():
        new_vec = vec.copy()
        mods = script.transition_modifier.get(phase, {})
        for outcome, multiplier in mods.items():
            idx = OUTCOME_IDX.get(outcome)
            if idx is not None:
                new_vec[idx] *= multiplier
        new_vec = np.clip(new_vec, 0, None)
        total = new_vec.sum()
        if total > 0:
            new_vec /= total
        modified[phase] = new_vec
    return modified


def composite_mu_across_scripts(
    script_mus: list[tuple[GameScript, np.ndarray]],
) -> np.ndarray:
    """
    Compute probability-weighted average mu across game scripts.

    script_mus: [(script, mu_array), ...]
    """
    weighted = sum(s.probability * mu for s, mu in script_mus)
    return weighted
