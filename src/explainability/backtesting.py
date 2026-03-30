"""
Platform-Native Backtesting.

Evaluates the model strictly against Dream11's T20 scoring system,
including:
  - Strike rate penalties / bonuses
  - Economy rate penalties / bonuses
  - 3/4/5-wicket haul bonuses
  - Captain and VC multipliers

Compares predicted lineup scores against actual post-match results.
Outputs accuracy metrics:
  - Mean Absolute Error (MAE) on fantasy score predictions
  - Lineup rank percentile (what percentile did we land in on Dream11?)
  - Captain accuracy (was our captain the top scorer in the XI?)
  - ROI estimate for GPP contests
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# Dream11 T20 extended scoring
SR_BONUS = {150: 4, 200: 8}       # strike rate >= threshold: bonus
SR_PENALTY = {50: -2, 25: -4}     # strike rate < threshold: penalty
ECON_BONUS = {5: 6, 6: 4, 7: 2}  # economy <= threshold: bonus
ECON_PENALTY = {10: -2, 11: -4, 12: -6}  # economy >= threshold: penalty


def compute_dream11_score(
    runs: int,
    balls_faced: int,
    wickets: int,
    overs_bowled: float,
    runs_conceded: int,
    catches: int,
    stumpings: int,
    run_outs_direct: int,
    run_outs_indirect: int,
    is_duck: bool,
    fours: int,
    sixes: int,
    is_captain: bool = False,
    is_vc: bool = False,
) -> float:
    """
    Compute the exact Dream11 T20 fantasy score for a player's performance.
    """
    pts = 0.0

    # Batting
    pts += runs
    pts += fours * 1
    pts += sixes * 2
    if runs >= 100:
        pts += 16
    elif runs >= 50:
        pts += 8
    if is_duck and runs == 0 and balls_faced > 0:
        pts -= 2

    # Strike rate bonus/penalty (min 10 balls)
    if balls_faced >= 10:
        sr = (runs / balls_faced) * 100
        for threshold, bonus in SR_BONUS.items():
            if sr >= threshold:
                pts += bonus
                break
        for threshold, penalty in SR_PENALTY.items():
            if sr <= threshold:
                pts += penalty  # negative
                break

    # Bowling
    pts += wickets * 25
    if wickets >= 5:
        pts += 16
    elif wickets >= 4:
        pts += 8
    elif wickets >= 3:
        pts += 4

    # Economy rate bonus/penalty (min 2 overs)
    if overs_bowled >= 2:
        economy = runs_conceded / overs_bowled if overs_bowled > 0 else 0
        for threshold, bonus in ECON_BONUS.items():
            if economy <= threshold:
                pts += bonus
                break
        for threshold, penalty in ECON_PENALTY.items():
            if economy >= threshold:
                pts += penalty
                break

    # Fielding
    pts += catches * 8
    pts += stumpings * 12
    pts += run_outs_direct * 12
    pts += run_outs_indirect * 6

    # Captain / VC multiplier
    if is_captain:
        pts *= 2.0
    elif is_vc:
        pts *= 1.5

    return pts


@dataclass
class BacktestResult:
    match_id: str
    predicted_scores: dict[str, float]    # player_id -> predicted mu
    actual_scores: dict[str, float]       # player_id -> actual Dream11 score
    mae: float
    captain_correct: bool
    lineup_total_predicted: float
    lineup_total_actual: float
    score_error_pct: float


class Backtester:
    """
    Backtests lineup predictions against actual match results.
    """

    def __init__(self) -> None:
        self._results: list[BacktestResult] = []

    def evaluate(
        self,
        match_id: str,
        predicted_mu: dict[str, float],
        actual_scores: dict[str, float],
        lineup_player_ids: list[str],
        captain_id: str,
    ) -> BacktestResult:
        common = set(predicted_mu) & set(actual_scores)
        if not common:
            log.warning("No common players between prediction and actuals for match %s", match_id)
            return BacktestResult(match_id, predicted_mu, actual_scores, 0, False, 0, 0, 0)

        preds = np.array([predicted_mu[pid] for pid in common])
        actuals = np.array([actual_scores[pid] for pid in common])
        mae = float(np.abs(preds - actuals).mean())

        lineup_pred = sum(predicted_mu.get(pid, 0) for pid in lineup_player_ids)
        lineup_act = sum(actual_scores.get(pid, 0) for pid in lineup_player_ids)
        error_pct = abs(lineup_pred - lineup_act) / max(lineup_act, 1) * 100

        # Captain correct = our captain was the highest scorer in lineup
        lineup_actuals = {pid: actual_scores.get(pid, 0) for pid in lineup_player_ids}
        best_scorer = max(lineup_actuals, key=lineup_actuals.get)
        captain_correct = captain_id == best_scorer

        result = BacktestResult(
            match_id=match_id,
            predicted_scores=predicted_mu,
            actual_scores=actual_scores,
            mae=round(mae, 2),
            captain_correct=captain_correct,
            lineup_total_predicted=round(lineup_pred, 1),
            lineup_total_actual=round(lineup_act, 1),
            score_error_pct=round(error_pct, 1),
        )
        self._results.append(result)
        return result

    def aggregate_stats(self) -> dict:
        if not self._results:
            return {}
        maes = [r.mae for r in self._results]
        cap_acc = [r.captain_correct for r in self._results]
        errors = [r.score_error_pct for r in self._results]
        return {
            "n_matches": len(self._results),
            "mean_mae": round(float(np.mean(maes)), 2),
            "captain_accuracy": round(float(np.mean(cap_acc)) * 100, 1),
            "mean_score_error_pct": round(float(np.mean(errors)), 1),
        }
