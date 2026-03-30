"""
FastAPI webhook server.

Endpoints:
  GET  /health                — liveness probe
  POST /webhook/toss          — toss event, triggers full pipeline
  POST /webhook/match-result  — post-match scores, updates EWMA
  GET  /lineup/{match_id}     — retrieve stored lineup for a match
"""
from __future__ import annotations

import hashlib
import hmac
import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request, Depends, BackgroundTasks
from fastapi.responses import JSONResponse

from config.settings import WEBHOOK_SECRET
from src.api.schemas import (
    TossWebhookPayload,
    MatchResultPayload,
    OrchestratorResponse,
    LineupResponse,
    PlayerResult,
    HealthResponse,
)
from src.deployment.orchestrator import Orchestrator, OrchestratorResult
from src.optimizer.solver import LineupResult

log = logging.getLogger(__name__)

app = FastAPI(
    title="Dream11 Stochastic MILP Engine",
    description="Toss-triggered fantasy cricket lineup optimizer.",
    version="1.0.0",
)

# In-memory result cache (replace with PostgreSQL in production)
_result_store: dict[str, OrchestratorResult] = {}


@lru_cache(maxsize=1)
def _orchestrator() -> Orchestrator:
    return Orchestrator()


# ── Signature verification ─────────────────────────────────────────────────

async def _verify_signature(request: Request) -> None:
    """Verify HMAC-SHA256 signature from webhook provider."""
    signature = request.headers.get("X-Webhook-Signature", "")
    if not signature:
        raise HTTPException(status_code=401, detail="Missing webhook signature")
    body = await request.body()
    expected = hmac.new(
        WEBHOOK_SECRET.encode(),
        body,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(signature, expected):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse()


@app.post("/webhook/toss", response_model=OrchestratorResponse)
async def toss_webhook(
    payload: TossWebhookPayload,
    background_tasks: BackgroundTasks,
):
    """
    Main entry point. Called when the toss result and playing XI are known.

    Runs the full pipeline synchronously and returns the optimal lineups.
    For long-running simulations (>30s) in production, offload to a
    background task queue (Celery / AWS SQS) and poll for results.
    """
    log.info("Toss webhook received for match %s", payload.match_id)

    raw = payload.model_dump()
    orch = _orchestrator()

    try:
        result = orch.run(raw)
    except Exception as e:
        log.exception("Orchestrator failed for match %s", payload.match_id)
        raise HTTPException(status_code=500, detail=str(e))

    _result_store[payload.match_id] = result
    return _build_response(result)


@app.post("/webhook/match-result")
async def match_result_webhook(payload: MatchResultPayload):
    """Record actual post-match scores to update player EWMA."""
    orch = _orchestrator()
    orch.record_match_results(payload.match_id, payload.player_scores)
    return {"status": "recorded", "match_id": payload.match_id}


@app.get("/lineup/{match_id}", response_model=OrchestratorResponse)
async def get_lineup(match_id: str):
    result = _result_store.get(match_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Lineup not found for this match")
    return _build_response(result)


# ── Helpers ────────────────────────────────────────────────────────────────

def _lineup_to_response(lineup: LineupResult, contest: str) -> LineupResponse:
    players_out = [
        PlayerResult(
            id=p.id,
            name=p.name,
            team=p.team,
            role=p.role.value,
            salary=p.salary,
            is_captain=(p.id == lineup.captain.id),
            is_vice_captain=(p.id == lineup.vice_captain.id),
        )
        for p in lineup.players
    ]
    return LineupResponse(
        contest=contest,
        players=players_out,
        captain=lineup.captain.name,
        vice_captain=lineup.vice_captain.name,
        expected_score=round(lineup.expected_score, 2),
        risk_adjusted_score=round(lineup.risk_adjusted_score, 2),
        captain_adjusted_score=round(lineup.captain_adjusted_score, 2),
    )


def _build_response(result: OrchestratorResult) -> OrchestratorResponse:
    return OrchestratorResponse(
        match_id=result.match_id,
        h2h=_lineup_to_response(result.h2h_lineup, "h2h") if result.h2h_lineup else None,
        gl=_lineup_to_response(result.gl_lineup, "gl") if result.gl_lineup else None,
        simulation_seconds=round(result.simulation_seconds, 3),
        optimization_seconds=round(result.optimization_seconds, 3),
        total_seconds=round(result.total_seconds, 3),
    )
