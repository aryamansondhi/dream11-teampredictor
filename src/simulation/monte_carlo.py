"""
Ball-by-ball Monte Carlo match simulator.

Runs N iterations of a T20 innings, tracking each player's fantasy points.
Outputs:
  - mu:   np.ndarray shape (n_players,)   — mean fantasy score
  - var:  np.ndarray shape (n_players,)   — variance
  - cov:  np.ndarray shape (n_players, n_players) — covariance matrix

Fantasy point rules (Dream11 T20):
  Batting   : 1pt/run, +1 four bonus, +2 six bonus,
              +8 half-century, +16 century, -2 duck
  Bowling   : 25pt/wicket (excl. run-outs), +8 LBW/bowled,
              +4 three-fer, +8 four-fer, +16 five-fer, +4 maiden
  Fielding  : +8 catch, +12 stumping, +12 direct run-out, +6 indirect run-out
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from config.settings import MONTE_CARLO_ITERATIONS, RANDOM_SEED
from src.data.models import MatchContext, Player, Role, Phase
from src.simulation.transition import (
    build_phase_priors,
    matchup_probabilities,
    OUTCOMES,
    N_OUTCOMES,
)

log = logging.getLogger(__name__)

# Over-to-phase mapping
def _phase(over: int) -> Phase:
    if over < 6:
        return Phase.POWERPLAY
    if over < 15:
        return Phase.MIDDLE
    return Phase.DEATH


@dataclass
class SimulationResult:
    players: list[Player]
    mu: np.ndarray          # shape (n,)
    var: np.ndarray         # shape (n,)
    cov: np.ndarray         # shape (n, n)
    all_scores: np.ndarray  # shape (n_iterations, n_players) — full sample matrix


def _infer_bowling_type(player: Player) -> str:
    """Heuristic: spinners typically listed as BOWL with 'spin' not inferable
    from Dream11 data alone — default pace, override via external lookup."""
    return "pace"


def _assign_batters(players: list[Player], batting_team: str, max_wickets: int = 10) -> list[Player]:
    """Return ordered batting lineup for a team, sorted by batting_order."""
    team_players = [p for p in players if p.team == batting_team]
    ordered = sorted(
        team_players,
        key=lambda p: p.batting_order if p.batting_order is not None else 99,
    )
    return ordered[:max_wickets]


def _assign_bowlers(players: list[Player], bowling_team: str) -> list[Player]:
    """Return players from the bowling team who can bowl."""
    team_players = [p for p in players if p.team == bowling_team]
    bowlers = [p for p in team_players if p.role in (Role.BOWL, Role.AR)]
    return sorted(bowlers, key=lambda p: p.bowling_order if p.bowling_order is not None else 99)


def _pick_bowler(bowlers: list[Player], over: int, over_counts: dict[str, int], max_overs: int = 4) -> Player:
    """
    Select which bowler bowls a given over.
    Simple rotation: pick the eligible bowler with fewest overs bowled.
    """
    eligible = [b for b in bowlers if over_counts.get(b.id, 0) < max_overs]
    if not eligible:
        eligible = bowlers  # fallback: ignore cap
    return min(eligible, key=lambda b: over_counts.get(b.id, 0))


class MonteCarloSimulator:
    """
    Simulates both innings of a T20 match N times.

    For each simulation:
      1. Simulate batting innings (overs 1-20) ball by ball.
      2. Track fantasy points accumulated by each player.
      3. Store the full score matrix for covariance estimation.
    """

    def __init__(
        self,
        context: MatchContext,
        historical_matrix: dict | None = None,
        n_iterations: int = MONTE_CARLO_ITERATIONS,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.context = context
        self.n_iterations = n_iterations
        self.rng = np.random.default_rng(seed)
        self.phase_priors = build_phase_priors(historical_matrix)

        # Index mapping player → column in score matrix
        self.players = context.players
        self.n_players = len(self.players)
        self.player_idx = {p.id: i for i, p in enumerate(self.players)}

    def run(self) -> SimulationResult:
        log.info("Starting Monte Carlo: %d iterations, %d players", self.n_iterations, self.n_players)

        all_scores = np.zeros((self.n_iterations, self.n_players))

        # Determine batting order from toss
        if self.context.toss_decision == "bat":
            first_bat = self.context.toss_winner
        else:
            teams = {p.team for p in self.context.players}
            first_bat = (teams - {self.context.toss_winner}).pop()

        teams = list({p.team for p in self.context.players})
        second_bat = teams[0] if teams[1] == first_bat else teams[1]

        for i in range(self.n_iterations):
            scores = np.zeros(self.n_players)
            self._simulate_innings(first_bat, second_bat, scores)
            self._simulate_innings(second_bat, first_bat, scores)
            all_scores[i] = scores

        mu = all_scores.mean(axis=0)
        var = all_scores.var(axis=0)
        cov = np.cov(all_scores.T)   # shape (n_players, n_players)

        log.info("Simulation complete. Mean score range: [%.1f, %.1f]", mu.min(), mu.max())
        return SimulationResult(
            players=self.players,
            mu=mu,
            var=var,
            cov=cov,
            all_scores=all_scores,
        )

    def _simulate_innings(self, batting_team: str, bowling_team: str, scores: np.ndarray) -> None:
        batters = _assign_batters(self.context.players, batting_team)
        bowlers = _assign_bowlers(self.context.players, bowling_team)

        if not batters or not bowlers:
            return

        wickets = 0
        batter_ptr = 2  # pointers 0=striker, 1=non-striker; next in at 2
        striker_idx = 0
        non_striker_idx = 1
        over_counts: dict[str, int] = {}  # bowler_id → overs bowled

        for over in range(20):
            if wickets >= 10:
                break
            if batter_ptr >= len(batters) and wickets >= len(batters) - 2:
                break

            phase = _phase(over)
            bowler = _pick_bowler(bowlers, over, over_counts)
            over_counts[bowler.id] = over_counts.get(bowler.id, 0) + 1

            runs_this_over = 0
            maiden_candidate = True
            bowler_wickets_over = 0

            for ball in range(6):
                if wickets >= 10:
                    break
                if striker_idx >= len(batters):
                    break

                striker = batters[striker_idx]
                bat_elo = striker.elo_vs_pace  # TODO: pick pace/spin per bowler

                probs = matchup_probabilities(
                    phase=phase,
                    bat_elo=bat_elo,
                    bowl_elo=bowler.bowl_elo_vs_rhb,
                    phase_priors=self.phase_priors,
                )
                outcome = OUTCOMES[self.rng.choice(N_OUTCOMES, p=probs)]

                if outcome == "W":
                    # Bowling points
                    self._add(scores, bowler.id, 25)
                    # LBW/bowled bonus (approx 30% of wickets)
                    if self.rng.random() < 0.30:
                        self._add(scores, bowler.id, 8)
                    bowler_wickets_over += 1
                    # Duck check for batter
                    if striker.id in self.player_idx:
                        striker_score_so_far = scores[self.player_idx[striker.id]]
                        if striker_score_so_far <= 0:
                            self._add(scores, striker.id, -2)
                    wickets += 1
                    striker_idx += 1
                    if batter_ptr < len(batters):
                        batter_ptr += 1
                else:
                    run_val = int(outcome)
                    # Batter fantasy points
                    self._add(scores, striker.id, run_val)         # base runs
                    if outcome == "4":
                        self._add(scores, striker.id, 1)           # boundary bonus
                    elif outcome == "6":
                        self._add(scores, striker.id, 2)           # six bonus

                    runs_this_over += run_val
                    if run_val > 0:
                        maiden_candidate = False

                    # Rotate strike on odd runs
                    if run_val % 2 == 1:
                        striker_idx, non_striker_idx = non_striker_idx, striker_idx

            # End-of-over milestone bonuses (half-century / century) tracked approximately
            # by checking cumulative scores at innings end (done below)
            if maiden_candidate and bowler_wickets_over == 0 and runs_this_over == 0:
                self._add(scores, bowler.id, 4)   # maiden

            # Rotate strike at end of over
            striker_idx, non_striker_idx = non_striker_idx, striker_idx

        # Post-innings: apply batting milestone bonuses
        for p in batters:
            if p.id not in self.player_idx:
                continue
            s = scores[self.player_idx[p.id]]
            # Approximate: score stored includes run value;
            # milestone bonus based on effective run contribution
            # (run pts = score before bonuses — approximated as score/1.1 for typical boundary rate)
            approx_runs = s / 1.05
            if approx_runs >= 100:
                self._add(scores, p.id, 16)
            elif approx_runs >= 50:
                self._add(scores, p.id, 8)

        # Bowler multi-wicket haul bonuses
        for bowler in bowlers:
            if bowler.id not in self.player_idx:
                continue
            # Re-derive wickets from score (25pts/wicket base)
            raw = scores[self.player_idx[bowler.id]]
            approx_w = int(raw // 25)
            if approx_w >= 5:
                self._add(scores, bowler.id, 16)
            elif approx_w >= 4:
                self._add(scores, bowler.id, 8)
            elif approx_w >= 3:
                self._add(scores, bowler.id, 4)

    def _add(self, scores: np.ndarray, player_id: str, pts: float) -> None:
        idx = self.player_idx.get(player_id)
        if idx is not None:
            scores[idx] += pts
