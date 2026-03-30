"""
Feature Store backed by Redis.

Responsibilities:
  - Persist and retrieve PlayerELO ratings
  - Persist and retrieve VenuePriors
  - Compute and cache EWMA of recent fantasy scores per player
  - Store computed transition matrices

All keys are namespaced under "d11:" to avoid collisions.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Optional

import numpy as np
import redis

from config.settings import REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_TTL
from src.data.elo import PlayerELO
from src.data.models import VenuePrior, Phase

log = logging.getLogger(__name__)

EWMA_SPAN = 10          # number of recent matches for EWMA


class FeatureStore:
    """
    Thread-safe Redis-backed feature store.

    Falls back gracefully when Redis is unavailable (returns defaults).
    """

    def __init__(self, host: str = REDIS_HOST, port: int = REDIS_PORT, db: int = REDIS_DB) -> None:
        try:
            self._r = redis.Redis(host=host, port=port, db=db, decode_responses=True, socket_connect_timeout=2)
            self._r.ping()
            self._available = True
            log.info("FeatureStore connected to Redis at %s:%d", host, port)
        except Exception as e:
            log.warning("Redis unavailable (%s). Running in-memory fallback.", e)
            self._r = None
            self._available = False
            self._cache: dict = {}

    # ── Low-level helpers ──────────────────────────────────────────────────

    def _set(self, key: str, value: str, ttl: int = REDIS_TTL) -> None:
        if self._available:
            self._r.setex(key, ttl, value)
        else:
            self._cache[key] = value

    def _get(self, key: str) -> Optional[str]:
        if self._available:
            return self._r.get(key)
        return self._cache.get(key)

    def _lpush(self, key: str, value: str, maxlen: int = 50) -> None:
        if self._available:
            pipe = self._r.pipeline()
            pipe.lpush(key, value)
            pipe.ltrim(key, 0, maxlen - 1)
            pipe.execute()
        else:
            lst = self._cache.setdefault(key, [])
            lst.insert(0, value)
            self._cache[key] = lst[:maxlen]

    def _lrange(self, key: str, start: int = 0, end: int = -1) -> list[str]:
        if self._available:
            return self._r.lrange(key, start, end)
        return self._cache.get(key, [])

    # ── ELO ratings ───────────────────────────────────────────────────────

    def save_elo(self, elo: PlayerELO) -> None:
        key = f"d11:elo:{elo.player_id}"
        self._set(key, json.dumps(asdict(elo)))

    def load_elo(self, player_id: str) -> PlayerELO:
        key = f"d11:elo:{player_id}"
        raw = self._get(key)
        if raw:
            return PlayerELO(**json.loads(raw))
        return PlayerELO(player_id=player_id)

    def bulk_save_elo(self, elos: dict[str, PlayerELO]) -> None:
        for elo in elos.values():
            self.save_elo(elo)

    # ── Venue priors ──────────────────────────────────────────────────────

    def save_venue_prior(self, prior: VenuePrior) -> None:
        key = f"d11:venue:{prior.venue_id}"
        d = asdict(prior)
        # Phase enum keys → strings
        d["four_rate"] = {k.value if isinstance(k, Phase) else k: v for k, v in d["four_rate"].items()}
        d["six_rate"] = {k.value if isinstance(k, Phase) else k: v for k, v in d["six_rate"].items()}
        self._set(key, json.dumps(d))

    def load_venue_prior(self, venue_id: str) -> VenuePrior:
        key = f"d11:venue:{venue_id}"
        raw = self._get(key)
        if raw:
            d = json.loads(raw)
            d["four_rate"] = {Phase(k): v for k, v in d["four_rate"].items()}
            d["six_rate"] = {Phase(k): v for k, v in d["six_rate"].items()}
            return VenuePrior(**d)
        return VenuePrior(venue_id=venue_id)

    # ── Fantasy score history / EWMA ──────────────────────────────────────

    def record_fantasy_score(self, player_id: str, score: float) -> None:
        key = f"d11:history:{player_id}"
        self._lpush(key, str(score), maxlen=50)
        # Invalidate cached EWMA
        self._set(f"d11:ewma:{player_id}", "", ttl=1)

    def get_ewma(self, player_id: str) -> float:
        """Return EWMA of the last EWMA_SPAN fantasy scores, or 0.0."""
        cache_key = f"d11:ewma:{player_id}"
        cached = self._get(cache_key)
        if cached:
            try:
                return float(cached)
            except ValueError:
                pass

        scores_raw = self._lrange(f"d11:history:{player_id}", 0, EWMA_SPAN - 1)
        if not scores_raw:
            return 0.0

        scores = np.array([float(s) for s in scores_raw])
        # Exponential weights: most recent gets highest weight
        weights = np.exp(np.linspace(0, 1, len(scores)))
        weights /= weights.sum()
        ewma = float(np.dot(weights, scores))
        self._set(cache_key, str(ewma), ttl=300)
        return ewma

    # ── Transition matrices ───────────────────────────────────────────────

    def save_transition_matrix(self, venue_id: str, matrix: dict) -> None:
        key = f"d11:transition:{venue_id}"
        self._set(key, json.dumps(matrix))

    def load_transition_matrix(self, venue_id: str) -> Optional[dict]:
        key = f"d11:transition:{venue_id}"
        raw = self._get(key)
        if raw:
            return json.loads(raw)
        return None

    # ── Batch player enrichment ───────────────────────────────────────────

    def enrich_players(self, players) -> None:
        """
        In-place populate ELO and EWMA fields on a list of Player objects.
        Called just before the optimizer runs.
        """
        for p in players:
            elo = self.load_elo(p.id)
            p.elo_vs_pace = elo.bat_vs_pace
            p.elo_vs_spin = elo.bat_vs_spin
            p.recent_form_ewma = self.get_ewma(p.id)
