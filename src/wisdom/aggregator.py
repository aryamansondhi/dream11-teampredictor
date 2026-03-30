"""
Wisdom of the Crowd — Multi-Source Ownership Aggregator.

Rather than relying on a single heuristic model for ownership,
this module aggregates projections from N expert/DFS sources and
produces a stabilized consensus with variance-based Differential flags.

Architecture
------------
  1. Source Registry: vetted projection providers (configured in .env)
  2. Hourly polling: fetch ownership projections from each source
  3. Consensus calculation: weighted mean (weights = historical accuracy)
  4. Variance signal: high cross-source variance → Differential flag
  5. Sentiment fusion: RoBERTa sentiment score adjusts the consensus
  6. Output: per-player WisdomProjection with consensus_ownership,
             differential_score, and market_disagreement_flag

The consensus ownership feeds directly into:
  - ContestOptimizer (GPP ownership cap constraint)
  - DirichletOpponentSimulator (α parameter)
  - Leverage Score (ceiling - consensus_ownership)

Mathematical model
------------------
  Let O_s(i) be ownership projection from source s for player i.
  w_s = historical accuracy weight for source s (Σw_s = 1)

  Consensus:    μ_i = Σ_s w_s * O_s(i)
  Disagreement: σ_i = Std(O_s(i)) across sources
  Leverage:     L_i = Ceiling_i - μ_i

  Differential flag: σ_i > DISAGREEMENT_THRESHOLD (default 8%)
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import httpx

from src.data.feature_store import FeatureStore

log = logging.getLogger(__name__)

DISAGREEMENT_THRESHOLD = 8.0   # % std dev across sources to flag as Differential
SENTIMENT_OWNERSHIP_CAP = 15.0  # max ownership shift from sentiment alone


@dataclass
class SourceProjection:
    source_name: str
    player_id: str
    projected_ownership: float
    projected_points: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class WisdomProjection:
    player_id: str
    consensus_ownership: float       # weighted mean across sources
    consensus_points: float          # weighted mean projected score
    source_disagreement: float       # std dev of ownership across sources
    is_differential: bool            # σ > DISAGREEMENT_THRESHOLD
    is_chalk: bool                   # consensus_ownership > 40%
    leverage_score: float            # ceiling - consensus_ownership
    sentiment_modifier: float        # from NLP pipeline (−1 to +1)
    final_ownership: float           # consensus + sentiment adjustment


class WisdomAggregator:
    """
    Multi-source ownership aggregator with sentiment fusion.

    In production, source_configs is populated from .env:
      WISDOM_SOURCES=rotogrinders,numberfire,fantasycruncher,...
      ROTOGRINDERS_API_KEY=...

    In the absence of live sources, falls back to the internal
    OwnershipModel projection.
    """

    def __init__(
        self,
        feature_store: Optional[FeatureStore] = None,
        source_weights: Optional[dict[str, float]] = None,
    ) -> None:
        self.fs = feature_store or FeatureStore()
        # Default equal weights; production calibrates by historical correlation
        self.source_weights = source_weights or {}

    # ── Source polling ─────────────────────────────────────────────────────

    async def poll_source(
        self,
        source_url: str,
        source_name: str,
        api_key: str,
        match_id: str,
    ) -> list[SourceProjection]:
        """
        Fetch ownership projections from a single external source.

        Expected response schema:
          [{"player_id": "...", "ownership": 12.5, "points": 45.0}, ...]
        """
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    source_url,
                    params={"match_id": match_id},
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as e:
            log.warning("Source %s unavailable: %s", source_name, e)
            return []

        projections = []
        for item in data:
            projections.append(SourceProjection(
                source_name=source_name,
                player_id=str(item.get("player_id", "")),
                projected_ownership=float(item.get("ownership", 0)),
                projected_points=float(item.get("points", 0)),
            ))
        return projections

    # ── Aggregation ────────────────────────────────────────────────────────

    def aggregate(
        self,
        source_projections: dict[str, list[SourceProjection]],
        ceiling: dict[str, float],
        sentiment_modifiers: dict[str, float] | None = None,
    ) -> dict[str, WisdomProjection]:
        """
        Aggregate projections from all sources into consensus projections.

        source_projections: {source_name -> [SourceProjection, ...]}
        ceiling:            {player_id -> 90th percentile score}
        sentiment_modifiers:{player_id -> sentiment score [-1, +1]}
        """
        # Collect all player IDs
        all_pids = set()
        for projs in source_projections.values():
            for p in projs:
                all_pids.add(p.player_id)

        if not all_pids:
            log.warning("No source projections available — returning empty aggregation")
            return {}

        # Normalise source weights
        sources = list(source_projections.keys())
        raw_weights = np.array([self.source_weights.get(s, 1.0) for s in sources])
        weights = raw_weights / raw_weights.sum() if raw_weights.sum() > 0 else raw_weights

        results = {}
        for pid in all_pids:
            ow_by_source = []
            pts_by_source = []

            for i, source in enumerate(sources):
                projs = {p.player_id: p for p in source_projections[source]}
                if pid in projs:
                    ow_by_source.append((weights[i], projs[pid].projected_ownership))
                    pts_by_source.append((weights[i], projs[pid].projected_points))

            if not ow_by_source:
                continue

            # Weighted mean
            w_arr = np.array([w for w, _ in ow_by_source])
            o_arr = np.array([o for _, o in ow_by_source])
            p_arr = np.array([p for _, p in pts_by_source]) if pts_by_source else np.zeros(1)

            w_arr /= w_arr.sum()
            consensus_ow = float(np.dot(w_arr, o_arr))
            consensus_pts = float(np.dot(w_arr, p_arr))
            disagreement = float(np.std(o_arr)) if len(o_arr) > 1 else 0.0

            # Sentiment adjustment (capped)
            sentiment = (sentiment_modifiers or {}).get(pid, 0.0)
            sentiment_shift = np.clip(sentiment * 10.0, -SENTIMENT_OWNERSHIP_CAP, SENTIMENT_OWNERSHIP_CAP)
            final_ow = max(0.0, consensus_ow + sentiment_shift)

            ceil = ceiling.get(pid, consensus_pts * 1.5)
            leverage = ceil - final_ow

            results[pid] = WisdomProjection(
                player_id=pid,
                consensus_ownership=round(consensus_ow, 2),
                consensus_points=round(consensus_pts, 2),
                source_disagreement=round(disagreement, 2),
                is_differential=disagreement > DISAGREEMENT_THRESHOLD,
                is_chalk=final_ow > 40.0,
                leverage_score=round(leverage, 2),
                sentiment_modifier=round(float(sentiment), 4),
                final_ownership=round(final_ow, 2),
            )

        log.info("Wisdom aggregation: %d players, %d sources", len(results), len(sources))
        return results

    def persist(self, projections: dict[str, WisdomProjection], match_id: str) -> None:
        """Cache consensus projections in Redis for fast retrieval."""
        for pid, proj in projections.items():
            key = f"d11:wisdom:{match_id}:{pid}"
            self.fs._set(key, json.dumps({
                "consensus_ownership": proj.consensus_ownership,
                "consensus_points": proj.consensus_points,
                "source_disagreement": proj.source_disagreement,
                "is_differential": proj.is_differential,
                "leverage_score": proj.leverage_score,
                "final_ownership": proj.final_ownership,
            }), ttl=7200)

    def load(self, match_id: str, player_ids: list[str]) -> dict[str, WisdomProjection]:
        """Load cached wisdom projections."""
        results = {}
        for pid in player_ids:
            key = f"d11:wisdom:{match_id}:{pid}"
            raw = self.fs._get(key)
            if raw:
                d = json.loads(raw)
                results[pid] = WisdomProjection(
                    player_id=pid,
                    consensus_ownership=d["consensus_ownership"],
                    consensus_points=d["consensus_points"],
                    source_disagreement=d["source_disagreement"],
                    is_differential=d["is_differential"],
                    is_chalk=d["consensus_ownership"] > 40.0,
                    leverage_score=d["leverage_score"],
                    sentiment_modifier=0.0,
                    final_ownership=d["final_ownership"],
                )
        return results

    # ── Fallback: internal model ───────────────────────────────────────────

    def from_internal_model(
        self,
        internal_ownership: dict,   # {player_id -> OwnershipProjection}
        ceiling: dict[str, float],
        sentiment_modifiers: dict[str, float] | None = None,
    ) -> dict[str, WisdomProjection]:
        """
        Build WisdomProjection from the internal OwnershipModel output
        when no external sources are configured.
        """
        results = {}
        for pid, ow_proj in internal_ownership.items():
            sentiment = (sentiment_modifiers or {}).get(pid, 0.0)
            shift = np.clip(sentiment * 10.0, -SENTIMENT_OWNERSHIP_CAP, SENTIMENT_OWNERSHIP_CAP)
            final_ow = max(0.0, ow_proj.projected_ownership + shift)
            ceil = ceiling.get(pid, ow_proj.projected_ownership * 1.5)

            results[pid] = WisdomProjection(
                player_id=pid,
                consensus_ownership=ow_proj.projected_ownership,
                consensus_points=0.0,
                source_disagreement=0.0,
                is_differential=False,
                is_chalk=final_ow > 40.0,
                leverage_score=ceil - final_ow,
                sentiment_modifier=round(float(sentiment), 4),
                final_ownership=round(final_ow, 2),
            )
        return results
