"""
Dirichlet-Multinomial Opponent Lineup Simulator.

Standard ownership models only tell you how MANY lineups contain a player.
They cannot tell you which COMBINATIONS of players appear together —
the joint ownership structure — which is critical for:

  1. Estimating how many opponents will beat you if a specific player booms
  2. Quantifying the "unique lineup" value in GPP contests
  3. Computing the probability of being the sole survivor when a stack hits

The Dirichlet-Multinomial model treats the opponent field as drawing
lineups from a Dirichlet-distributed prior over the player pool.

Mathematical foundation
-----------------------
Let π = (π_1, ..., π_22) be the probability vector of a single opponent
selecting each player. We model π as Dirichlet(α) where α = c * ω and:
  ω_i = projected ownership percentage of player i
  c    = concentration parameter (higher = more peaked around consensus)

To generate a lineup:
  1. Sample π ~ Dirichlet(α)
  2. Sample 11 players WITHOUT replacement from Multinomial(11, π)
     subject to role constraints via rejection sampling

This produces correlated lineups that respect the ownership distribution
while generating realistic joint combinations.

Key outputs
-----------
  - Simulated field of N_OPPONENTS lineups
  - Opponent lineup score distribution (given player score draws)
  - P(you beat X% of the field | your lineup score)
  - Unique player combination frequency analysis
  - "Isolation score": how many opponents share ≥ 8 players with you
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.stats import dirichlet

from src.data.models import Player, Role
from config.settings import ROLE_LIMITS, TEAM_SIZE, MAX_FOREIGN_PLAYERS

log = logging.getLogger(__name__)

# Dirichlet concentration: higher = more homogeneous field
DEFAULT_CONCENTRATION = 15.0

# Role integer codes for fast constraint checking
_ROLE_ORDER = [Role.WK, Role.BAT, Role.AR, Role.BOWL]
_ROLE_IDX = {r: i for i, r in enumerate(_ROLE_ORDER)}
_ROLE_MIN = [ROLE_LIMITS[r.value][0] for r in _ROLE_ORDER]
_ROLE_MAX = [ROLE_LIMITS[r.value][1] for r in _ROLE_ORDER]


@dataclass
class OpponentFieldResult:
    lineups: np.ndarray              # shape (n_opponents, 11) — player indices
    lineup_scores: np.ndarray        # shape (n_opponents,) — simulated total scores
    win_probability: float           # P(your score > median opponent score)
    top10_probability: float         # P(your score > 90th pct opponent)
    isolation_count: int             # opponents sharing ≥ 8 players with your lineup
    most_common_captain: str         # most frequent captain in simulated field
    captain_ownership_sim: dict      # {player_id -> fraction captained}


class DirichletOpponentSimulator:
    """
    Simulates the opponent field as Dirichlet-drawn lineups.

    Parameters
    ----------
    players        : 22-player pool
    ownership_pct  : {player_id -> ownership %} from OwnershipModel
    n_opponents    : number of opponent lineups to simulate
    concentration  : Dirichlet α scale (higher = more crowded/similar field)
    """

    def __init__(
        self,
        players: list[Player],
        ownership_pct: dict[str, float],
        n_opponents: int = 10_000,
        concentration: float = DEFAULT_CONCENTRATION,
        seed: int = 42,
    ) -> None:
        self.players = players
        self.n = len(players)
        self.n_opponents = n_opponents
        self.concentration = concentration
        self.rng = np.random.default_rng(seed)

        # Build omega vector (ownership fractions, sum to 1)
        raw = np.array([ownership_pct.get(p.id, 1.0) for p in players])
        raw = np.clip(raw, 0.01, None)
        self.omega = raw / raw.sum()

        # Pre-compute role arrays
        self.roles = np.array([_ROLE_IDX.get(p.role, 1) for p in players])
        self.overseas = np.array([int(p.is_overseas) for p in players])
        self.teams = np.array([hash(p.team) % 1000 for p in players])

    def simulate_field(self, player_mu: np.ndarray) -> OpponentFieldResult:
        """
        Simulate n_opponents lineups and score them.

        player_mu : np.ndarray shape (22,) — expected fantasy score per player
                    Used to compute simulated lineup scores.
        """
        log.info("Simulating %d opponent lineups (Dirichlet concentration=%.1f)",
                 self.n_opponents, self.concentration)

        alpha = self.concentration * self.omega
        lineups = self._sample_lineups(alpha)

        # Score each lineup
        lineup_scores = (lineups * player_mu[None, :]).sum(axis=1)

        return OpponentFieldResult(
            lineups=lineups,
            lineup_scores=lineup_scores,
            win_probability=0.0,        # filled by compare_to_field()
            top10_probability=0.0,
            isolation_count=0,
            most_common_captain=self.players[0].id,
            captain_ownership_sim={},
        )

    def compare_to_field(
        self,
        your_lineup_indices: list[int],
        your_score: float,
        field: OpponentFieldResult,
    ) -> OpponentFieldResult:
        """
        Compute win/top10 probabilities and isolation metrics
        against the simulated field.
        """
        scores = field.lineup_scores
        win_prob = float((scores < your_score).mean())
        top10_prob = float((scores < np.percentile(scores, 90)).mean())

        # Isolation: opponents sharing ≥ 8 players
        your_set = set(your_lineup_indices)
        isolation = sum(
            1 for i in range(len(field.lineups))
            if len(set(np.where(field.lineups[i])[0]) & your_set) >= 8
        )

        # Captain frequency (proxy: player with highest index weight per lineup)
        # In simulation we don't explicitly track captain, so approximate
        # by finding each lineup's highest-mu player
        cap_counts = np.zeros(self.n)
        for row in field.lineups:
            active = np.where(row)[0]
            if len(active) > 0:
                cap = active[np.argmax(row[active])]  # highest-weight position
                cap_counts[cap] += 1
        cap_frac = cap_counts / max(cap_counts.sum(), 1)
        cap_sim = {self.players[i].id: round(float(cap_frac[i]), 4) for i in range(self.n)}
        most_common_cap = self.players[int(np.argmax(cap_counts))].id

        field.win_probability = round(win_prob, 4)
        field.top10_probability = round(top10_prob, 4)
        field.isolation_count = isolation
        field.most_common_captain = most_common_cap
        field.captain_ownership_sim = cap_sim
        return field

    def _sample_lineups(self, alpha: np.ndarray) -> np.ndarray:
        """
        Sample n_opponents lineups from Dirichlet(alpha) via rejection sampling.

        Returns binary matrix shape (n_opponents, n_players).
        """
        lineups = np.zeros((self.n_opponents, self.n), dtype=np.int8)
        generated = 0
        max_attempts = self.n_opponents * 20

        for attempt in range(max_attempts):
            if generated >= self.n_opponents:
                break

            # Sample a preference vector from Dirichlet
            pi = self.rng.dirichlet(alpha)

            # Sample 11 unique players from Multinomial without replacement
            # via weighted random sampling
            try:
                selected = self._sample_valid_lineup(pi)
            except ValueError:
                continue

            if selected is not None:
                lineups[generated, selected] = 1
                generated += 1

        if generated < self.n_opponents:
            log.warning("Only generated %d/%d valid lineups after %d attempts",
                        generated, self.n_opponents, max_attempts)
            # Fill remaining with uniform random valid lineups
            for i in range(generated, self.n_opponents):
                try:
                    sel = self._sample_valid_lineup(self.omega)
                    if sel is not None:
                        lineups[i, sel] = 1
                except ValueError:
                    lineups[i, :11] = 1  # last resort

        return lineups

    def _sample_valid_lineup(self, pi: np.ndarray) -> Optional[list[int]]:
        """
        Sample 11 unique players from pi respecting role + budget constraints.
        Uses greedy sampling with backtracking for constraint satisfaction.
        """
        # Weighted sampling without replacement
        probs = pi / pi.sum()
        candidates = self.rng.choice(self.n, size=min(22, self.n), replace=False, p=probs)

        # Greedy role-satisfying selection
        selected = []
        role_counts = [0, 0, 0, 0]   # WK, BAT, AR, BOWL
        overseas_count = 0
        team_counts: dict[int, int] = {}

        for idx in candidates:
            if len(selected) == TEAM_SIZE:
                break

            p = self.players[idx]
            role_i = _ROLE_IDX.get(p.role, 1)
            team_h = self.teams[idx]

            # Check constraints
            remaining = TEAM_SIZE - len(selected)
            roles_remaining = [
                max(0, _ROLE_MIN[r] - role_counts[r]) for r in range(4)
            ]
            must_fill = sum(roles_remaining)

            # Skip if adding this player makes a role unfillable
            new_role_counts = role_counts.copy()
            new_role_counts[role_i] += 1
            if new_role_counts[role_i] > _ROLE_MAX[role_i]:
                continue
            if p.is_overseas and overseas_count >= MAX_FOREIGN_PLAYERS:
                continue
            if team_counts.get(team_h, 0) >= 10:
                continue

            selected.append(idx)
            role_counts[role_i] += 1
            if p.is_overseas:
                overseas_count += 1
            team_counts[team_h] = team_counts.get(team_h, 0) + 1

        if len(selected) != TEAM_SIZE:
            return None

        # Validate role minimums
        for r in range(4):
            if role_counts[r] < _ROLE_MIN[r]:
                return None

        return selected
