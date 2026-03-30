"""Tests for the webhook payload parser."""
import pytest

from src.data.live_api import parse_webhook_payload
from src.data.models import Role


SAMPLE_PAYLOAD = {
    "match_id": "match_001",
    "team_a": "Mumbai Indians",
    "team_b": "Chennai Super Kings",
    "venue_id": "wankhede",
    "toss_winner": "Mumbai Indians",
    "toss_decision": "bat",
    "players": [
        {"id": f"p{i}", "name": f"Player{i}", "team": "Mumbai Indians" if i < 12 else "Chennai Super Kings",
         "role": ["wk", "bat", "bat", "bat", "bat", "ar", "ar", "bowl", "bowl", "bowl", "bowl"][i % 11],
         "salary": 9.0 + i * 0.1, "is_overseas": i in (2, 13), "batting_order": i + 1}
        for i in range(22)
    ],
}


def test_parse_returns_match_context():
    ctx = parse_webhook_payload(SAMPLE_PAYLOAD)
    assert ctx.match_id == "match_001"
    assert ctx.team_a == "Mumbai Indians"
    assert ctx.venue_id == "wankhede"
    assert ctx.toss_decision == "bat"


def test_parse_returns_22_players():
    ctx = parse_webhook_payload(SAMPLE_PAYLOAD)
    assert len(ctx.players) == 22


def test_parse_roles_correctly():
    ctx = parse_webhook_payload(SAMPLE_PAYLOAD)
    roles = {p.role for p in ctx.players}
    assert Role.WK in roles
    assert Role.BAT in roles
    assert Role.AR in roles
    assert Role.BOWL in roles


def test_parse_overseas_flag():
    ctx = parse_webhook_payload(SAMPLE_PAYLOAD)
    overseas = [p for p in ctx.players if p.is_overseas]
    assert len(overseas) == 2


def test_parse_salary_values():
    ctx = parse_webhook_payload(SAMPLE_PAYLOAD)
    for p in ctx.players:
        assert p.salary >= 9.0
