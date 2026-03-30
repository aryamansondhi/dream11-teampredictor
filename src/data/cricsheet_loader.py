"""
Cricsheet data loader.

Parses Cricsheet ball-by-ball YAML/JSON files and produces:
  - Delivery-level DataFrames for transition matrix estimation
  - Player historical fantasy score records for ELO / EWMA seeding
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Generator

import numpy as np
import pandas as pd
import yaml


# ── Fantasy point rules (Dream11 T20) ─────────────────────────────────────
BATTING_POINTS = {
    "run": 1,
    "boundary_4": 1,    # bonus
    "boundary_6": 2,    # bonus
    "half_century": 8,
    "century": 16,
    "duck": -2,
}
BOWLING_POINTS = {
    "wicket": 25,
    "lbw_bowled_bonus": 8,
    "three_wicket_haul": 4,
    "four_wicket_haul": 8,
    "five_wicket_haul": 16,
    "maiden": 4,
}
FIELDING_POINTS = {
    "catch": 8,
    "stumping": 12,
    "run_out_direct": 12,
    "run_out_throw": 6,
}


def _fantasy_batting(runs: int, dismissed: bool, how_out: str) -> float:
    pts = runs * BATTING_POINTS["run"]
    fours = 0  # Cricsheet doesn't give boundary count per ball; summed later
    pts += BATTING_POINTS["half_century"] if runs >= 50 else 0
    pts += BATTING_POINTS["century"] if runs >= 100 else 0
    if dismissed and runs == 0:
        pts += BATTING_POINTS["duck"]
    return float(pts)


def _fantasy_bowling(wickets: int, maidens: int, lbw_bowled: int) -> float:
    pts = wickets * BOWLING_POINTS["wicket"]
    pts += lbw_bowled * BOWLING_POINTS["lbw_bowled_bonus"]
    pts += maidens * BOWLING_POINTS["maiden"]
    if wickets >= 5:
        pts += BOWLING_POINTS["five_wicket_haul"]
    elif wickets >= 4:
        pts += BOWLING_POINTS["four_wicket_haul"]
    elif wickets >= 3:
        pts += BOWLING_POINTS["three_wicket_haul"]
    return float(pts)


def _parse_cricsheet_file(path: Path) -> dict:
    """Load a single Cricsheet YAML or JSON file."""
    suffix = path.suffix.lower()
    with open(path) as fh:
        if suffix in (".yaml", ".yml"):
            return yaml.safe_load(fh)
        return json.load(fh)


def _over_to_phase(over: int) -> str:
    if over < 6:
        return "powerplay"
    if over < 15:
        return "middle"
    return "death"


def _extract_deliveries(match: dict) -> list[dict]:
    """Flatten all deliveries from a Cricsheet match dict into a list of records."""
    records = []
    innings_list = match.get("innings", [])
    for inn_idx, innings in enumerate(innings_list):
        batting_team = innings.get("team", "")
        overs = innings.get("overs", [])
        for over_obj in overs:
            over_num = over_obj.get("over", 0)
            phase = _over_to_phase(over_num)
            for ball_obj in over_obj.get("deliveries", []):
                batter = ball_obj.get("batter", "")
                bowler = ball_obj.get("bowler", "")
                runs_obj = ball_obj.get("runs", {})
                batter_runs = runs_obj.get("batter", 0)
                extras = runs_obj.get("extras", 0)
                total_runs = runs_obj.get("total", batter_runs + extras)

                wicket = ball_obj.get("wickets", [])
                is_wicket = len(wicket) > 0
                how_out = wicket[0].get("kind", "") if is_wicket else ""

                records.append({
                    "innings": inn_idx + 1,
                    "over": over_num,
                    "phase": phase,
                    "batting_team": batting_team,
                    "batter": batter,
                    "bowler": bowler,
                    "batter_runs": batter_runs,
                    "extras": extras,
                    "total_runs": total_runs,
                    "is_wicket": is_wicket,
                    "how_out": how_out,
                    "is_boundary_4": batter_runs == 4,
                    "is_boundary_6": batter_runs == 6,
                })
    return records


def load_match_deliveries(data_dir: str) -> pd.DataFrame:
    """
    Walk *data_dir* recursively and load all Cricsheet files.

    Returns a delivery-level DataFrame with columns:
      match_id, innings, over, phase, batting_team, batter, bowler,
      batter_runs, extras, total_runs, is_wicket, how_out,
      is_boundary_4, is_boundary_6
    """
    rows = []
    for path in Path(data_dir).rglob("*.y*ml"):
        try:
            match = _parse_cricsheet_file(path)
        except Exception:
            continue
        deliveries = _extract_deliveries(match)
        match_id = path.stem
        for d in deliveries:
            d["match_id"] = match_id
        rows.extend(deliveries)

    for path in Path(data_dir).rglob("*.json"):
        try:
            match = _parse_cricsheet_file(path)
        except Exception:
            continue
        deliveries = _extract_deliveries(match)
        match_id = path.stem
        for d in deliveries:
            d["match_id"] = match_id
        rows.extend(deliveries)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def build_player_fantasy_records(deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate delivery data into per-player, per-match fantasy score records.
    Returns DataFrame: [match_id, player, role_inferred, fantasy_score]
    """
    if deliveries.empty:
        return pd.DataFrame(columns=["match_id", "player", "fantasy_score"])

    # Batting aggregation
    bat = (
        deliveries.groupby(["match_id", "batter"])
        .agg(
            runs=("batter_runs", "sum"),
            fours=("is_boundary_4", "sum"),
            sixes=("is_boundary_6", "sum"),
        )
        .reset_index()
        .rename(columns={"batter": "player"})
    )
    bat["fantasy_score"] = (
        bat["runs"]
        + bat["fours"]          # +1 bonus per four
        + bat["sixes"] * 2      # +2 bonus per six
        + (bat["runs"] >= 50).astype(int) * 8
        + (bat["runs"] >= 100).astype(int) * 8  # 8 more on top of half-century
        + (bat["runs"] == 0).astype(int) * (-2)
    )

    # Bowling aggregation
    bowl = (
        deliveries[deliveries["is_wicket"] & ~deliveries["how_out"].isin(["run out", "retired hurt"])]
        .groupby(["match_id", "bowler"])
        .agg(wickets=("is_wicket", "sum"))
        .reset_index()
        .rename(columns={"bowler": "player"})
    )
    lbw_bowl = (
        deliveries[deliveries["how_out"].isin(["lbw", "bowled"])]
        .groupby(["match_id", "bowler"])
        .size()
        .reset_index(name="lbw_bowled")
        .rename(columns={"bowler": "player"})
    )
    bowl = bowl.merge(lbw_bowl, on=["match_id", "player"], how="left").fillna(0)
    bowl["fantasy_score"] = (
        bowl["wickets"] * 25
        + bowl["lbw_bowled"] * 8
        + (bowl["wickets"] >= 3).astype(int) * 4
        + (bowl["wickets"] >= 4).astype(int) * 4
        + (bowl["wickets"] >= 5).astype(int) * 8
    )

    bat["source"] = "bat"
    bowl["source"] = "bowl"
    combined = pd.concat(
        [bat[["match_id", "player", "fantasy_score", "source"]],
         bowl[["match_id", "player", "fantasy_score", "source"]]],
        ignore_index=True,
    )
    total = (
        combined.groupby(["match_id", "player"])["fantasy_score"]
        .sum()
        .reset_index()
    )
    return total


def compute_transition_matrix(deliveries: pd.DataFrame) -> dict:
    """
    Build empirical outcome transition probabilities by phase.

    Returns a nested dict:
      { phase -> { outcome -> probability } }
    where outcome ∈ {0, 1, 2, 3, 4, 6, "W"}
    """
    if deliveries.empty:
        # Sensible defaults
        return _default_transition_matrix()

    result = {}
    for phase, grp in deliveries.groupby("phase"):
        outcomes = grp["batter_runs"].copy().astype(object)
        outcomes[grp["is_wicket"]] = "W"
        counts = outcomes.value_counts()
        total = counts.sum()
        result[phase] = {str(k): float(v) / total for k, v in counts.items()}

    return result


def _default_transition_matrix() -> dict:
    """Fallback transition probabilities (from published T20 research)."""
    return {
        "powerplay": {"0": 0.35, "1": 0.30, "2": 0.08, "3": 0.01, "4": 0.14, "6": 0.06, "W": 0.06},
        "middle":    {"0": 0.38, "1": 0.32, "2": 0.08, "3": 0.01, "4": 0.10, "6": 0.05, "W": 0.06},
        "death":     {"0": 0.30, "1": 0.27, "2": 0.07, "3": 0.01, "4": 0.13, "6": 0.10, "W": 0.12},
    }
