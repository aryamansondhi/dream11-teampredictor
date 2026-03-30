"""
AWS Lambda handler.

Triggered by:
  - API Gateway / EventBridge webhook (toss event)
  - EventBridge scheduled rule (post-match score ingestion)

Lambda payload shapes:
  Toss:   { "source": "toss",   "body": { ...TossWebhookPayload... } }
  Result: { "source": "result", "body": { ...MatchResultPayload... } }
"""
from __future__ import annotations

import json
import logging

from src.deployment.orchestrator import Orchestrator

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

_orch: Orchestrator | None = None


def _get_orchestrator() -> Orchestrator:
    """Reuse the orchestrator across warm Lambda invocations."""
    global _orch
    if _orch is None:
        _orch = Orchestrator()
    return _orch


def handler(event: dict, context) -> dict:
    """
    Lambda entry point.

    Returns a dict with statusCode and body (JSON string).
    """
    source = event.get("source", "toss")
    body = event.get("body", {})

    # API Gateway wraps body as a JSON string
    if isinstance(body, str):
        body = json.loads(body)

    orch = _get_orchestrator()

    try:
        if source == "toss":
            result = orch.run(body)
            lineups = {}
            if result.h2h_lineup:
                lineups["h2h"] = {
                    "captain": result.h2h_lineup.captain.name,
                    "vice_captain": result.h2h_lineup.vice_captain.name,
                    "players": [p.name for p in result.h2h_lineup.players],
                    "expected_score": round(result.h2h_lineup.captain_adjusted_score, 2),
                }
            if result.gl_lineup:
                lineups["gl"] = {
                    "captain": result.gl_lineup.captain.name,
                    "vice_captain": result.gl_lineup.vice_captain.name,
                    "players": [p.name for p in result.gl_lineup.players],
                    "expected_score": round(result.gl_lineup.captain_adjusted_score, 2),
                }
            payload = {
                "match_id": result.match_id,
                "lineups": lineups,
                "timing": {
                    "simulation_s": round(result.simulation_seconds, 2),
                    "optimization_s": round(result.optimization_seconds, 2),
                    "total_s": round(result.total_seconds, 2),
                },
            }
            return {"statusCode": 200, "body": json.dumps(payload)}

        elif source == "result":
            match_id = body.get("match_id", "unknown")
            player_scores = body.get("player_scores", {})
            orch.record_match_results(match_id, player_scores)
            return {"statusCode": 200, "body": json.dumps({"status": "recorded"})}

        else:
            return {"statusCode": 400, "body": json.dumps({"error": f"Unknown source: {source}"})}

    except Exception as e:
        log.exception("Lambda handler error")
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
