"""
Live cricket data API client.

Supports:
  - REST polling for match info, toss, and playing XI
  - WebSocket streaming for ball-by-ball live events
  - Parsing the webhook payload sent at toss time

Designed against the Roanuz Cricket API v5 schema.
Swap the URL/key in .env to use Sportradar or any equivalent API.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator, Callable, Optional

import httpx
import websockets

from config.settings import CRICKET_API_KEY, CRICKET_API_BASE, CRICKET_WS_URL
from src.data.models import MatchContext, Player, Role, VenuePrior

log = logging.getLogger(__name__)

_ROLE_MAP = {
    "wicketkeeper": Role.WK,
    "wk": Role.WK,
    "batter": Role.BAT,
    "batsman": Role.BAT,
    "bat": Role.BAT,
    "allrounder": Role.AR,
    "all-rounder": Role.AR,
    "ar": Role.AR,
    "bowler": Role.BOWL,
    "bowl": Role.BOWL,
}


def _parse_role(raw: str) -> Role:
    return _ROLE_MAP.get(raw.lower().strip(), Role.BAT)


class CricketAPIClient:
    """
    Async REST client for the live cricket data API.

    All methods return parsed domain objects; raw API responses
    are kept internal to this class.
    """

    def __init__(
        self,
        api_key: str = CRICKET_API_KEY,
        base_url: str = CRICKET_API_BASE,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def _get(self, path: str) -> dict:
        url = f"{self._base}/{path.lstrip('/')}"
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=self._headers)
            resp.raise_for_status()
            return resp.json()

    async def get_match_info(self, match_id: str) -> dict:
        """Raw match metadata."""
        return await self._get(f"/match/{match_id}/")

    async def get_playing_xi(self, match_id: str) -> list[dict]:
        """Returns list of player dicts for both teams."""
        data = await self._get(f"/match/{match_id}/squads/")
        players = []
        for team in data.get("teams", []):
            team_name = team.get("name", "")
            for p in team.get("players", []):
                players.append({
                    "id": str(p.get("key", p.get("id", ""))),
                    "name": p.get("name", ""),
                    "team": team_name,
                    "role": p.get("playing_role", "bat"),
                    "salary": float(p.get("fantasy_credit", 9.0)),
                    "is_overseas": bool(p.get("is_overseas", False)),
                    "batting_order": p.get("batting_position"),
                    "bowling_order": p.get("bowling_position"),
                })
        return players

    async def build_match_context(self, match_id: str) -> MatchContext:
        """Assemble a MatchContext from live API data."""
        info = await self.get_match_info(match_id)
        squad_raw = await self.get_playing_xi(match_id)

        toss = info.get("toss", {})
        venue = info.get("venue", {})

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
            team_a=info.get("teams", [{}])[0].get("name", "Team A"),
            team_b=info.get("teams", [{}])[1].get("name", "Team B"),
            venue_id=venue.get("key", venue.get("name", "unknown")),
            toss_winner=toss.get("winner", ""),
            toss_decision=toss.get("decision", "bat"),
            players=players,
        )


def parse_webhook_payload(payload: dict) -> MatchContext:
    """
    Parse the webhook payload sent at toss time.

    Expected shape (generic — adapt to your API provider):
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


# ── WebSocket live stream ─────────────────────────────────────────────────

async def stream_live_deliveries(
    match_id: str,
    on_delivery: Callable[[dict], None],
    ws_url: str = CRICKET_WS_URL,
) -> None:
    """
    Connect to a live WebSocket feed and call *on_delivery* for each ball.

    The WS server is expected to push JSON messages with at least:
      { "type": "delivery", "match_id": "...", "data": { ... } }
    """
    if not ws_url:
        log.warning("CRICKET_WS_URL not set — live streaming disabled.")
        return

    url = f"{ws_url}/match/{match_id}/stream"
    log.info("Connecting to live WebSocket: %s", url)

    async with websockets.connect(url, extra_headers={"Authorization": f"Bearer {CRICKET_API_KEY}"}) as ws:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "delivery" and msg.get("match_id") == match_id:
                on_delivery(msg["data"])
