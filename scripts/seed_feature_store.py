"""
One-time script: seed the feature store from Cricsheet data.

Usage:
    python scripts/seed_feature_store.py --data-dir /path/to/cricsheet/t20s

This will:
  1. Load all Cricsheet YAML files
  2. Train ELO ratings from delivery history
  3. Compute per-venue transition matrices
  4. Seed player EWMA from historical fantasy scores
  5. Save everything to Redis
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cricsheet_loader import (
    load_match_deliveries,
    build_player_fantasy_records,
    compute_transition_matrix,
)
from src.data.elo import ELOSystem
from src.data.feature_store import FeatureStore
from src.data.models import VenuePrior

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main(data_dir: str, venue_id: str = "global") -> None:
    log.info("Loading deliveries from %s …", data_dir)
    deliveries = load_match_deliveries(data_dir)

    if deliveries.empty:
        log.warning("No deliveries found. Check the data directory.")
        return

    log.info("Loaded %d deliveries from %d matches", len(deliveries), deliveries["match_id"].nunique())

    # ── ELO ratings ────────────────────────────────────────────────────────
    log.info("Training ELO ratings …")
    elo_system = ELOSystem()
    elo_system.train_on_deliveries(
        deliveries,
        bowler_types={},   # empty → all treated as pace; extend with real data
        batter_hands={},   # empty → all treated as RHB
    )

    fs = FeatureStore()
    fs.bulk_save_elo(elo_system._ratings)
    log.info("Saved %d ELO records", len(elo_system._ratings))

    # ── Transition matrix ──────────────────────────────────────────────────
    log.info("Computing transition matrix …")
    matrix = compute_transition_matrix(deliveries)
    fs.save_transition_matrix(venue_id, matrix)
    log.info("Saved transition matrix for venue '%s'", venue_id)

    # ── Player EWMA ────────────────────────────────────────────────────────
    log.info("Computing player fantasy score history …")
    history = build_player_fantasy_records(deliveries)
    for _, row in history.iterrows():
        fs.record_fantasy_score(str(row["player"]), float(row["fantasy_score"]))
    log.info("Seeded EWMA history for %d players", history["player"].nunique())

    log.info("Feature store seeding complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed feature store from Cricsheet data")
    parser.add_argument("--data-dir", required=True, help="Path to Cricsheet YAML directory")
    parser.add_argument("--venue-id", default="global", help="Venue identifier for transition matrix")
    args = parser.parse_args()
    main(args.data_dir, args.venue_id)
