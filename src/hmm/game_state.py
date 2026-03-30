"""
Hidden Markov Model (HMM) Game State Engine.

Traditional transition matrices assume a Markov property: the next
delivery outcome depends only on the current phase (powerplay/middle/death).
This is a significant oversimplification — the true game state is a
latent variable driven by momentum, pitch deterioration, and fatigue.

This module models the T20 innings as a Hidden Markov Model where:

  Observed (emissions): delivery outcomes (0,1,2,3,4,6,W)
  Hidden states:        game momentum / pitch condition regimes

Hidden states (5 regimes)
-------------------------
  0 — Settled: low-risk batting, controlled bowling
  1 — Momentum_Batting: batter in control, boundaries flowing
  2 — Momentum_Bowling: bowling dominant, wickets building
  3 — Collapse: rapid wicket fall phase
  4 — Slog: death-over acceleration, maximum aggression

The HMM learns:
  A — Transition matrix (5×5): P(state_t+1 | state_t)
  B — Emission matrix (5×7): P(outcome | state)
  π — Initial state distribution

At inference time (toss + playing XI known):
  1. Load venue-prior A and B from training
  2. Run forward algorithm to score current game trajectory
  3. Decode most probable state sequence (Viterbi)
  4. Feed current state into Monte Carlo as a prior weight on outcomes

This allows the simulator to dynamically shift probability weights
mid-innings rather than only switching at fixed phase boundaries.

Libraries
---------
  hmmlearn.hmm.CategoricalHMM — discrete emission HMM
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from hmmlearn.hmm import CategoricalHMM

from src.simulation.transition import OUTCOMES, N_OUTCOMES, OUTCOME_IDX

log = logging.getLogger(__name__)

N_STATES = 5
STATE_NAMES = ["settled", "momentum_batting", "momentum_bowling", "collapse", "slog"]

# Outcome integer mapping for hmmlearn (must be 0-indexed integers)
OUTCOME_INT = {o: i for i, o in enumerate(OUTCOMES)}  # "0"→0, "1"→1, ... "W"→6

# ── Prior emission matrices per hidden state ──────────────────────────────────
# Each row is P(outcome | state) for outcomes [0,1,2,3,4,6,W]
# These serve as initialisation priors; training refines them.
_PRIOR_EMISSIONS = np.array([
    # 0=dot  1=1   2=2   3=3   4=4   5=6   6=W
    [0.38,  0.32, 0.08, 0.01, 0.09, 0.04, 0.08],  # settled
    [0.25,  0.28, 0.10, 0.02, 0.18, 0.10, 0.07],  # momentum_batting
    [0.45,  0.30, 0.07, 0.01, 0.05, 0.02, 0.10],  # momentum_bowling
    [0.40,  0.25, 0.05, 0.01, 0.05, 0.02, 0.22],  # collapse
    [0.20,  0.22, 0.08, 0.02, 0.18, 0.18, 0.12],  # slog
], dtype=float)

# ── Prior transition matrix ───────────────────────────────────────────────────
_PRIOR_TRANSITIONS = np.array([
    # settled  mom_bat  mom_bowl  collapse  slog
    [0.60,    0.15,    0.15,     0.05,     0.05],  # settled
    [0.20,    0.55,    0.10,     0.05,     0.10],  # momentum_batting
    [0.20,    0.10,    0.55,     0.10,     0.05],  # momentum_bowling
    [0.10,    0.05,    0.30,     0.50,     0.05],  # collapse
    [0.10,    0.20,    0.10,     0.10,     0.50],  # slog
], dtype=float)


@dataclass
class HMMInferenceResult:
    current_state: int
    state_name: str
    state_probabilities: np.ndarray    # shape (N_STATES,) — posterior at last step
    emission_weights: np.ndarray       # shape (N_OUTCOMES,) — blend for simulator
    viterbi_sequence: list[int]        # most probable state sequence


class CricketHMM:
    """
    HMM-based game state engine for T20 innings.

    Training
    --------
    Train once on a large Cricsheet delivery corpus.
    The fitted model is serialised and reloaded at inference time.

    Inference
    ---------
    Given the delivery sequence so far in the current innings,
    compute the posterior state distribution and return a
    blended emission vector for the Monte Carlo simulator.
    """

    def __init__(
        self,
        n_states: int = N_STATES,
        n_iter: int = 200,
        random_state: int = 42,
    ) -> None:
        self.n_states = n_states
        self.model = CategoricalHMM(
            n_components=n_states,
            n_iter=n_iter,
            random_state=random_state,
            verbose=False,
        )
        self._initialise_priors()
        self._trained = False

    def _initialise_priors(self) -> None:
        """Set prior emission and transition matrices as starting point."""
        self.model.startprob_ = np.array([0.60, 0.20, 0.10, 0.05, 0.05])
        self.model.transmat_  = _PRIOR_TRANSITIONS.copy()
        self.model.emissionprob_ = _PRIOR_EMISSIONS.copy()

    # ── Training ──────────────────────────────────────────────────────────

    def train(self, delivery_sequences: list[list[str]]) -> None:
        """
        Train on a list of delivery outcome sequences.

        delivery_sequences: list of innings, each a list of outcome strings
            e.g. [["0","1","4","W","0","6"], ["1","2","0",...], ...]
        """
        # Convert to integer arrays
        X_list = [
            np.array([[OUTCOME_INT[o]] for o in seq], dtype=int)
            for seq in delivery_sequences
            if len(seq) >= 5
        ]
        if not X_list:
            log.warning("No sequences provided for HMM training.")
            return

        X_concat = np.vstack(X_list)
        lengths = [len(seq) for seq in X_list]

        log.info("Training HMM on %d sequences, %d total deliveries",
                 len(X_list), len(X_concat))
        self.model.fit(X_concat, lengths)
        self._trained = True
        log.info("HMM training complete. Log-likelihood: %.2f",
                 self.model.score(X_concat, lengths))

    # ── Inference ─────────────────────────────────────────────────────────

    def infer_state(self, delivery_sequence: list[str]) -> HMMInferenceResult:
        """
        Given the observed delivery sequence so far in an innings,
        return the current hidden state and a blended emission vector.

        If the sequence is empty (pre-match), returns the prior state.
        """
        if not delivery_sequence:
            # Return prior: settled state
            state_probs = self.model.startprob_.copy()
            state = int(np.argmax(state_probs))
            emission = _PRIOR_EMISSIONS[state].copy()
            return HMMInferenceResult(
                current_state=state,
                state_name=STATE_NAMES[state],
                state_probabilities=state_probs,
                emission_weights=emission,
                viterbi_sequence=[state],
            )

        X = np.array([[OUTCOME_INT.get(o, 0)] for o in delivery_sequence], dtype=int)

        # Viterbi decoding — most probable state sequence
        try:
            log_prob, state_seq = self.model.decode(X, algorithm="viterbi")
        except Exception as e:
            log.warning("Viterbi decode failed (%s), falling back to prior", e)
            return self.infer_state([])

        current_state = int(state_seq[-1])

        # Forward algorithm — posterior probability of each state at last step
        try:
            _, fwd = self.model.score_samples(X)
            state_probs = fwd[-1]
        except Exception:
            state_probs = np.eye(self.n_states)[current_state]

        # Blended emission: probability-weighted average of all state emissions
        emission = state_probs @ self.model.emissionprob_

        return HMMInferenceResult(
            current_state=current_state,
            state_name=STATE_NAMES[current_state],
            state_probabilities=state_probs,
            emission_weights=emission,
            viterbi_sequence=list(state_seq),
        )

    def pre_match_emission(self, over: int, wickets_fallen: int) -> np.ndarray:
        """
        Pre-match (no observed deliveries): return an emission vector
        based on over and wickets as a proxy for likely game state.

        Used at toss time to seed the Monte Carlo prior.
        """
        if wickets_fallen >= 6:
            state = 3  # collapse
        elif over >= 16:
            state = 4  # slog
        elif over <= 5:
            state = 0  # settled
        else:
            state = 0  # default settled for middle overs pre-match

        return self.model.emissionprob_[state].copy()

    # ── Serialisation ─────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "trained": self._trained}, f)
        log.info("HMM saved to %s", path)

    def load(self, path: str) -> None:
        if not Path(path).exists():
            log.warning("HMM model file not found at %s. Using priors.", path)
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self._trained = data["trained"]
        log.info("HMM loaded from %s (trained=%s)", path, self._trained)


def build_hmm_adjusted_priors(
    hmm: CricketHMM,
    base_priors: dict[str, np.ndarray],
    delivery_history: list[str],
    blend_alpha: float = 0.4,
) -> dict[str, np.ndarray]:
    """
    Blend base phase priors with HMM-inferred emission vector.

    blend_alpha: weight given to HMM emission (0 = ignore HMM, 1 = pure HMM)

    Returns updated phase_priors dict for the Monte Carlo simulator.
    """
    result = hmm.infer_state(delivery_history)
    hmm_emission = result.emission_weights  # shape (N_OUTCOMES,)

    adjusted = {}
    for phase, base_vec in base_priors.items():
        # Weighted blend
        blended = (1 - blend_alpha) * base_vec + blend_alpha * hmm_emission
        blended = np.clip(blended, 1e-8, None)
        blended /= blended.sum()
        adjusted[phase] = blended

    log.debug("HMM state: %s (probs: %s)", result.state_name,
              np.round(result.state_probabilities, 3))
    return adjusted
