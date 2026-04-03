"""
Live cricket data API client — CricAPI (cricketdata.org) backend.

Endpoints used:
  GET /currentMatches?apikey=...&offset=0   — live/upcoming matches
  GET /match?apikey=...&id=MATCH_ID         — match info + toss
  GET /match_squads?apikey=...&id=MATCH_ID  — playing XI with roles

Auth: query parameter (not Bearer header).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator, Callable, Optional

import httpx

from config.settings import CRICKET_API_KEY, CRICKET_API_BASE
from src.data.models import MatchContext, Player, Role, VenuePrior

log = logging.getLogger(__name__)

_ROLE_MAP = {
    "wicketkeeper": Role.WK,
    "wk": Role.WK,
    "wk-batter": Role.WK,
    "batter": Role.BAT,
    "batsman": Role.BAT,
    "bat": Role.BAT,
    "allrounder": Role.AR,
    "all-rounder": Role.AR,
    "batting allrounder": Role.AR,
    "bowling allrounder": Role.AR,
    "ar": Role.AR,
    "bowler": Role.BOWL,
    "bowl": Role.BOWL,
}


def _parse_role(raw: str) -> Role:
    return _ROLE_MAP.get(raw.lower().strip(), Role.BAT)


class CricketAPIClient:
    """
    Async REST client for CricAPI (api.cricapi.com/v1).

    Authentication is via ?apikey= query parameter.
    """

    def __init__(
        self,
        api_key: str = CRICKET_API_KEY,
        base_url: str = CRICKET_API_BASE,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._key = api_key

    async def _get(self, path: str, **params) -> dict:
        url = f"{self._base}/{path.lstrip('/')}"
        params["apikey"] = self._key
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "success":
                raise ValueError(f"CricAPI error: {data}")
            return data

    async def get_current_matches(self, offset: int = 0) -> list[dict]:
        """Return all current matches (fantasy-enabled T20s prioritised)."""
        data = await self._get("currentMatches", offset=offset)
        return data.get("data", [])

    async def get_upcoming_ipl_matches(self) -> list[dict]:
        """Return upcoming IPL T20 matches with fantasy enabled."""
        matches = await self.get_current_matches()
        return [
            m for m in matches
            if m.get("fantasyEnabled")
            and m.get("matchType") == "t20"
            and not m.get("matchEnded")
        ]

    async def get_match_info(self, match_id: str) -> dict:
        """Raw match metadata including toss info."""
        data = await self._get("match", id=match_id)
        return data.get("data", {})

    async def get_match_squads(self, match_id: str) -> list[dict]:
        """
        Returns playing XI for both teams.
        CricAPI endpoint: /match_squads?apikey=...&id=MATCH_ID
        """
        data = await self._get("match_squads", id=match_id)
        raw = data.get("data", [])

        players = []
        for team_entry in raw:
            team_name = team_entry.get("name", "")
            for p in team_entry.get("players", []):
                role_raw = p.get("role", "batter")
                players.append({
                    "id": str(p.get("id", p.get("pid", ""))),
                    "name": p.get("name", ""),
                    "team": team_name,
                    "role": role_raw,
                    "salary": float(p.get("fantasyPlayerRating", 9.0)),
                    "is_overseas": bool(p.get("country", "") not in ("India", "")),
                    "batting_order": p.get("battingOrder"),
                    "bowling_order": p.get("bowlingOrder"),
                })
        return players

    async def build_match_context(self, match_id: str) -> MatchContext:
        """Assemble a MatchContext from live CricAPI data."""
        info = await self.get_match_info(match_id)
        squad_raw = await self.get_match_squads(match_id)

        # Parse toss — CricAPI puts it in the match info string or toss field
        toss_info = info.get("toss", {})
        toss_winner = toss_info.get("winner", "")
        toss_decision = toss_info.get("decision", "bat")

        teams = info.get("teams", ["Team A", "Team B"])
        venue = info.get("venue", "unknown")

        players = [
            Player(
                id=p["id"],
                name=p["name"],
                team=p["team"],
                role=_parse_role(p["role"]),
                salary=p["salary"],
                is_overseas=p["is_overseas"],
                batting_order=p.get("batting_order"),
                bowling_order=p.get("bowling_order"),
            )
            for p in squad_raw
        ]

        return MatchContext(
            match_id=match_id,
            team_a=teams[0] if len(teams) > 0 else "Team A",
            team_b=teams[1] if len(teams) > 1 else "Team B",
            venue_id=venue.replace(" ", "_").lower(),
            toss_winner=toss_winner,
            toss_decision=toss_decision,
            players=players,
        )


def parse_webhook_payload(payload: dict) -> MatchContext:
    """
    Parse the toss webhook payload into a MatchContext.

    Shape:
    {
      "match_id": "...",
      "team_a": "...",
      "team_b": "...",
      "venue_id": "...",
      "toss_winner": "...",
      "toss_decision": "bat"|"field",
      "players": [
        {
          "id": "...", "name": "...", "team": "...",
          "role": "bat"|"bowl"|"ar"|"wk",
          "salary": 9.5, "is_overseas": false,
          "batting_order": 3, "bowling_order": null
        }, ...
      ]
    }
    """
    players = [
        Player(
            id=str(p["id"]),
            name=p["name"],
            team=p["team"],
            role=_parse_role(p.get("role", "bat")),
            salary=float(p.get("salary", 9.0)),
            is_overseas=bool(p.get("is_overseas", False)),
            batting_order=p.get("batting_order"),
            bowling_order=p.get("bowling_order"),
        )
        for p in payload.get("players", [])
    ]
    return MatchContext(
        match_id=str(payload["match_id"]),
        team_a=payload.get("team_a", ""),
        team_b=payload.get("team_b", ""),
        venue_id=payload.get("venue_id", "unknown"),
        toss_winner=payload.get("toss_winner", ""),
        toss_decision=payload.get("toss_decision", "bat"),
        players=players,
    )


async def stream_live_deliveries(
    match_id: str,
    on_delivery: Callable[[dict], None],
    poll_interval: float = 30.0,
) -> None:
    """
    Poll CricAPI for live ball-by-ball data every poll_interval seconds.

    CricAPI does not provide WebSocket streaming on the free/basic tier.
    This function polls the match endpoint and calls on_delivery for each
    new delivery detected since the last poll.
    """
    client = CricketAPIClient()
    seen_balls: set[str] = set()
    log.info("Starting live delivery polling for match %s", match_id)

    while True:
        try:
            info = await client.get_match_info(match_id)
            score = info.get("score", [])
            for inning in score:
                key = f"{inning.get('inning','')}-{inning.get('r','')}-{inning.get('w','')}-{inning.get('o','')}"
                if key not in seen_balls:
                    seen_balls.add(key)
                    on_delivery({
                        "match_id": match_id,
                        "inning": inning.get("inning"),
                        "runs": inning.get("r"),
                        "wickets": inning.get("w"),
                        "overs": inning.get("o"),
                    })
            if info.get("matchEnded"):
                log.info("Match %s ended. Stopping poll.", match_id)
                break
        except Exception as e:
            log.warning("Live poll error for %s: %s", match_id, e)

        await asyncio.sleep(poll_interval)
