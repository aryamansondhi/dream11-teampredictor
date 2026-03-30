"""
Impact Player & Substitute Logic (IPL-specific) — XGBoost backend.

Calculates P_Subbed_In and P_Subbed_Out for each player using an
XGBoost binary classifier trained on historical impact sub events.

Features for XGBoost classifier
---------------------------------
  1. toss_decision:      0=bat_first, 1=field_first
  2. humidity_pct:       current humidity (dew proxy for 2nd innings value)
  3. wicket_probability: P(wicket in next 3 overs) from HMM/transition matrix
  4. match_phase:        0=powerplay, 1=middle, 2=death
  5. player_role:        0=WK, 1=BAT, 2=AR, 3=BOWL
  6. batting_order:      player batting position (1-11)
  7. bowling_order:      player bowling position (1-5, 0 if non-bowler)
  8. team_batting_first: 1 if player's team bats first

Output: P(player is substituted in as Impact Player) ∈ [0, 1]
        P(player is substituted out) ∈ [0, 1]

The adjusted_mu_factor is then:
  1 + 0.15 × P_in   (extra upside from potential sub entry)
  1 - 0.25 × P_out  (reduced upside from early exit risk)

Heuristic fallback (used when no training data is available):
  Retains original hand-coded logic from Module 5 of Blueprint.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.data.models import Player, Role, MatchContext

log = logging.getLogger(__name__)

# XGBoost hyperparameters (tuned for small cricket dataset)
_XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": 42,
}

_ROLE_IDX = {Role.WK: 0, Role.BAT: 1, Role.AR: 2, Role.BOWL: 3}


@dataclass
class ImpactPlayerAdjustment:
    player_id: str
    p_plays: float              # P(player is active when they could contribute)
    p_subbed_in: float          # P(used as Impact Player substitute coming in)
    p_subbed_out: float         # P(subbed out, reducing 2nd-innings contribution)
    adjusted_mu_factor: float   # multiply base mu by this


class ImpactPlayerModel:
    """
    Adjusts fantasy score expectations for IPL Impact Player substitution rule.

    With an XGBoost model trained on historical sub events, provides
    data-driven P_in / P_out estimates. Falls back to heuristic when
    no training data is available.

    Toss context determines roles of likely substitutes:
      - Batting first: teams sub OUT specialist bowlers to add a bat in 2nd innings
        (reduces 2nd innings bowling projections for the batting team's spare bowlers)
      - Fielding first: teams sub IN a bowler after seeing the target
        (reduces batting projections for specialist batters on the bowling team)
    """

    def __init__(self) -> None:
        self._model_in = None    # XGBoost for P(subbed_in)
        self._model_out = None   # XGBoost for P(subbed_out)
        self._is_trained = False
        self._backend = "heuristic"
        # Context features set at match time
        self._humidity: float = 65.0
        self._wicket_prob: float = 0.15
        self._match_phase: int = 0

    def set_context(
        self,
        humidity_pct: float = 65.0,
        wicket_probability: float = 0.15,
        match_phase: int = 0,
    ) -> None:
        """Update live match context features for prediction."""
        self._humidity = humidity_pct
        self._wicket_prob = wicket_probability
        self._match_phase = match_phase

    def train(
        self,
        X_in: np.ndarray,
        y_in: np.ndarray,
        X_out: np.ndarray,
        y_out: np.ndarray,
    ) -> None:
        """
        Train XGBoost classifiers for P(subbed_in) and P(subbed_out).

        X shape: (n_samples, 8) — features listed in module docstring
        y shape: (n_samples,)  — binary label (1 = was subbed in/out)
        """
        try:
            import xgboost as xgb

            self._model_in = xgb.XGBClassifier(**_XGB_PARAMS)
            self._model_in.fit(X_in, y_in)

            self._model_out = xgb.XGBClassifier(**_XGB_PARAMS)
            self._model_out.fit(X_out, y_out)

            self._is_trained = True
            self._backend = "xgboost"
            log.info(
                "ImpactPlayerModel (XGBoost) trained: %d sub-in, %d sub-out samples",
                len(X_in), len(X_out)
            )

        except ImportError:
            log.warning("XGBoost not installed — using heuristic fallback")
            self._backend = "heuristic"
        except Exception as e:
            log.error("XGBoost training error: %s. Using heuristic.", e)
            self._backend = "heuristic"

    def compute(self, context: MatchContext) -> dict[str, ImpactPlayerAdjustment]:
        adjustments = {}
        batting_first = context.toss_winner if context.toss_decision == "bat" else (
            context.team_b if context.toss_winner == context.team_a else context.team_a
        )
        bowling_first = context.team_b if batting_first == context.team_a else context.team_a
        toss_decision_enc = 0 if context.toss_decision == "bat" else 1

        for p in context.players:
            if self._is_trained and self._model_in is not None:
                adj = self._xgb_compute(
                    p, batting_first, bowling_first, toss_decision_enc
                )
            else:
                adj = self._heuristic_compute(p, batting_first, bowling_first)
            adjustments[p.id] = adj

        return adjustments

    def _build_features(
        self,
        player: Player,
        batting_first: str,
        toss_decision_enc: int,
    ) -> np.ndarray:
        """Build 8-feature vector for XGBoost prediction."""
        role_enc = _ROLE_IDX.get(player.role, 1)
        team_bats_first = int(player.team == batting_first)
        return np.array([[
            toss_decision_enc,
            self._humidity / 100.0,
            self._wicket_prob,
            self._match_phase / 2.0,
            role_enc / 3.0,
            (player.batting_order or 11) / 11.0,
            (player.bowling_order or 0) / 5.0,
            team_bats_first,
        ]], dtype=np.float32)

    def _xgb_compute(
        self,
        player: Player,
        batting_first: str,
        bowling_first: str,
        toss_decision_enc: int,
    ) -> ImpactPlayerAdjustment:
        """XGBoost-based P_in / P_out estimation."""
        feat = self._build_features(player, batting_first, toss_decision_enc)

        try:
            p_in = float(self._model_in.predict_proba(feat)[0, 1])
            p_out = float(self._model_out.predict_proba(feat)[0, 1])
        except Exception as e:
            log.debug("XGBoost predict error for %s: %s", player.id, e)
            p_in, p_out = 0.0, 0.0

        # Clip to reasonable bounds
        p_in = float(np.clip(p_in, 0.0, 0.5))
        p_out = float(np.clip(p_out, 0.0, 0.4))

        factor = 1.0 + 0.15 * p_in - 0.25 * p_out
        return ImpactPlayerAdjustment(
            player_id=player.id,
            p_plays=1.0 - p_out,
            p_subbed_in=p_in,
            p_subbed_out=p_out,
            adjusted_mu_factor=max(0.4, factor),
        )

    def _heuristic_compute(
        self,
        player: Player,
        batting_first: str,
        bowling_first: str,
    ) -> ImpactPlayerAdjustment:
        """
        Original hand-coded heuristic (retained as fallback).
        """
        role = player.role

        if player.team == batting_first:
            if role == Role.BOWL:
                p_subbed_out = 0.25
                p_subbed_in = 0.0
                factor = 1.0 - 0.25 * p_subbed_out
            elif role == Role.BAT and (player.batting_order or 99) >= 8:
                p_subbed_in = 0.35
                p_subbed_out = 0.0
                factor = 1.0 + 0.15 * p_subbed_in
            else:
                p_subbed_in = 0.0
                p_subbed_out = 0.0
                factor = 1.0
        else:
            if role == Role.BAT and (player.batting_order or 99) >= 7:
                p_subbed_out = 0.30
                p_subbed_in = 0.0
                factor = 1.0 - 0.25 * p_subbed_out
            elif role == Role.BOWL and (player.bowling_order or 99) >= 5:
                p_subbed_in = 0.30
                p_subbed_out = 0.0
                factor = 1.0 + 0.10 * p_subbed_in
            else:
                p_subbed_in = 0.0
                p_subbed_out = 0.0
                factor = 1.0

        return ImpactPlayerAdjustment(
            player_id=player.id,
            p_plays=1.0 - p_subbed_out,
            p_subbed_in=p_subbed_in,
            p_subbed_out=p_subbed_out,
            adjusted_mu_factor=max(0.4, factor),
        )


def apply_impact_adjustments(
    mu: np.ndarray,
    players: list[Player],
    adjustments: dict[str, ImpactPlayerAdjustment],
) -> np.ndarray:
    """Apply impact player factors to the mu vector (returns copy)."""
    adjusted = mu.copy()
    for i, p in enumerate(players):
        adj = adjustments.get(p.id)
        if adj:
            adjusted[i] *= adj.adjusted_mu_factor
    return adjusted
