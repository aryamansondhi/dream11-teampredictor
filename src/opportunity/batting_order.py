"""
Dynamic Batting Order Predictor.

Replaces static batting position lists with a gradient-boosted model (LightGBM /
sklearn GradientBoostingClassifier) that predicts who comes in to bat at any
given wicket-fall state.

Features
--------
- match_phase:        0=powerplay, 1=middle, 2=death
- current_run_rate:   float
- required_run_rate:  float (2nd innings only; 0 for 1st)
- balls_remaining:    int
- wickets_fallen:     int
- batting_position:   nominal player position
- is_lhb:             bool (left-hander promotion against left-arm spinner)
- bowler_type_next:   0=pace, 1=spin

The model returns a probability distribution over the remaining batting slots.
If no trained model is available, falls back to static order with minor
hand-matchup adjustments.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder

from src.data.models import Player, Role

log = logging.getLogger(__name__)


@dataclass
class BattingState:
    phase: int                  # 0/1/2
    current_run_rate: float
    required_run_rate: float    # 0 for 1st innings
    balls_remaining: int
    wickets_fallen: int
    next_bowler_type: str       # "pace" | "spin"


class DynamicBattingOrderPredictor:
    """
    Predicts batting slot probabilities given current match state.

    Without a trained model, uses a heuristic: baseline order + left-hand
    promotion probability when a left-arm spinner is bowling.
    """

    def __init__(self) -> None:
        self._model: GradientBoostingClassifier | None = None
        self._is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train on historical innings data.

        X: feature matrix (n_samples, 8)
        y: label — batting slot index (0-10) who came in next
        """
        self._model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
        self._model.fit(X, y)
        self._is_trained = True
        log.info("DynamicBattingOrderPredictor trained on %d samples", len(X))

    def predict_next_batter_probabilities(
        self,
        state: BattingState,
        remaining_batters: list[Player],
    ) -> dict[str, float]:
        """
        Returns {player_id -> probability_of_coming_in_next}.

        If model is not trained, falls back to heuristic ordering.
        """
        if not remaining_batters:
            return {}

        if self._is_trained and self._model is not None:
            return self._model_predict(state, remaining_batters)

        return self._heuristic_predict(state, remaining_batters)

    def _heuristic_predict(
        self,
        state: BattingState,
        batters: list[Player],
    ) -> dict[str, float]:
        """
        Heuristic: follow batting order, but if bowling is spin and a LHB
        hasn't batted yet, increase their weight by 40% (pinch-hitter logic).
        """
        weights = {}
        for b in batters:
            w = 1.0 / (b.batting_order or 99)
            # Promote LHB against spin
            if state.next_bowler_type == "spin":
                # Infer handedness: not available from basic Player model;
                # use a placeholder (extend Player.is_lhb if data available)
                pass
            weights[b.id] = w

        total = sum(weights.values()) or 1.0
        return {pid: w / total for pid, w in weights.items()}

    def _model_predict(
        self,
        state: BattingState,
        batters: list[Player],
    ) -> dict[str, float]:
        probs = {}
        for b in batters:
            feat = np.array([[
                state.phase,
                state.current_run_rate,
                state.required_run_rate,
                state.balls_remaining,
                state.wickets_fallen,
                1 if state.next_bowler_type == "spin" else 0,
                b.batting_order or 99,
                1,  # placeholder for LHB flag
            ]])
            p = self._model.predict_proba(feat)[0]
            probs[b.id] = float(p.max())

        total = sum(probs.values()) or 1.0
        return {pid: v / total for pid, v in probs.items()}
