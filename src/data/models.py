"""Core data models shared across the system."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Role(str, Enum):
    WK = "WK"
    BAT = "BAT"
    AR = "AR"
    BOWL = "BOWL"


class Phase(str, Enum):
    POWERPLAY = "powerplay"   # overs 1-6
    MIDDLE = "middle"         # overs 7-15
    DEATH = "death"           # overs 16-20


@dataclass
class Player:
    """A single player in the playing XI."""
    id: str
    name: str
    team: str
    role: Role
    salary: float
    is_overseas: bool = False
    batting_order: Optional[int] = None    # 1-11, None if bowler unlikely to bat
    bowling_order: Optional[int] = None   # 1-5, None if non-bowler

    # Pre-computed ELO / form features (populated by FeatureStore)
    elo_vs_pace: float = 1000.0
    elo_vs_spin: float = 1000.0
    bowl_elo_vs_rhb: float = 1000.0
    bowl_elo_vs_lhb: float = 1000.0
    recent_form_ewma: float = 0.0          # EWMA of last-N fantasy scores


@dataclass
class VenuePrior:
    """Bayesian venue priors derived from historical data."""
    venue_id: str
    avg_first_innings_score: float = 160.0
    avg_second_innings_score: float = 150.0
    pace_wicket_pct: float = 0.55          # fraction of wickets to pace
    spin_wicket_pct: float = 0.45
    powerplay_run_rate: float = 7.5
    middle_run_rate: float = 7.0
    death_run_rate: float = 10.0
    # Historical boundary rates by phase
    four_rate: dict = field(default_factory=lambda: {
        Phase.POWERPLAY: 0.12,
        Phase.MIDDLE: 0.09,
        Phase.DEATH: 0.11,
    })
    six_rate: dict = field(default_factory=lambda: {
        Phase.POWERPLAY: 0.04,
        Phase.MIDDLE: 0.05,
        Phase.DEATH: 0.08,
    })


@dataclass
class MatchContext:
    """Everything known at toss time."""
    match_id: str
    team_a: str
    team_b: str
    venue_id: str
    toss_winner: str
    toss_decision: str      # "bat" | "field"
    players: list[Player]   # exactly 22 (11 per side)
    venue_prior: VenuePrior = field(default=None)

    def __post_init__(self):
        if self.venue_prior is None:
            self.venue_prior = VenuePrior(venue_id=self.venue_id)
