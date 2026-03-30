"""Pydantic request/response schemas for the FastAPI server."""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class PlayerPayload(BaseModel):
    id: str
    name: str
    team: str
    role: str                          # "bat"|"bowl"|"ar"|"wk"
    salary: float = Field(ge=1.0, le=20.0)
    is_overseas: bool = False
    batting_order: Optional[int] = None
    bowling_order: Optional[int] = None


class TossWebhookPayload(BaseModel):
    match_id: str
    team_a: str
    team_b: str
    venue_id: str
    toss_winner: str
    toss_decision: str = Field(pattern="^(bat|field)$")
    players: list[PlayerPayload] = Field(min_length=22, max_length=22)


class PlayerResult(BaseModel):
    id: str
    name: str
    team: str
    role: str
    salary: float
    is_captain: bool = False
    is_vice_captain: bool = False


class LineupResponse(BaseModel):
    contest: str
    players: list[PlayerResult]
    captain: str
    vice_captain: str
    expected_score: float
    risk_adjusted_score: float
    captain_adjusted_score: float


class OrchestratorResponse(BaseModel):
    match_id: str
    h2h: Optional[LineupResponse] = None
    gl: Optional[LineupResponse] = None
    simulation_seconds: float
    optimization_seconds: float
    total_seconds: float


class MatchResultPayload(BaseModel):
    match_id: str
    player_scores: dict[str, float]    # {player_id -> actual fantasy score}


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
