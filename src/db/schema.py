"""
PostgreSQL SQLAlchemy ORM Schema.

Five tables covering the full match analytics pipeline:

  1. dim_match_context        — match metadata (toss, venue, teams)
  2. fact_ball_by_ball        — delivery-level outcomes for training data
  3. fact_impact_subs         — late-swap / tactical substitution records
  4. sensor_telemetry_log     — micro-climate sensor readings per over
  5. player_biomechanics      — bat speed / contact quality index per delivery
                                (JSONB column + GIN index for semi-structured data)

Design principles
-----------------
  - UUID primary keys (no integer sequences — safe for distributed inserts)
  - Composite indexes on (match_id, over_number) for time-series queries
  - GIN index on player_biomechanics.metrics for JSONB key-value search
  - Enum types defined at DB level for referential integrity
  - All timestamps as TIMESTAMPTZ for timezone safety
  - Soft-delete via is_active flag (no hard DELETEs on fact tables)

Usage
-----
  from src.db.schema import Base, engine
  Base.metadata.create_all(engine)

  # or with alembic for migrations
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker

# ── Engine setup ───────────────────────────────────────────────────────────

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://dream11:dream11@localhost:5432/dream11"
)

engine = create_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    echo=False,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


# ── Base ───────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ── Enum types ─────────────────────────────────────────────────────────────

TossDecisionEnum = Enum("bat", "field", name="toss_decision_enum")
PlayerRoleEnum   = Enum("WK", "BAT", "AR", "BOWL", name="player_role_enum")
SeverityEnum     = Enum("none", "light", "moderate", "heavy", name="dew_severity_enum")
InningsEnum      = Enum("1", "2", name="innings_enum")
OutcomeEnum      = Enum("0", "1", "2", "3", "4", "6", "W", "WD", "NB",
                        name="ball_outcome_enum")


# ── Table 1: dim_match_context ─────────────────────────────────────────────

class MatchContext(Base):
    """
    Dimension table: one row per T20 match.

    Denormalised for read performance — venue details embedded directly
    rather than a separate dim_venue join.
    """
    __tablename__ = "dim_match_context"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    match_id = Column(String(64), unique=True, nullable=False, index=True)
    team_a = Column(String(64), nullable=False)
    team_b = Column(String(64), nullable=False)
    venue_id = Column(String(64), nullable=False)
    venue_name = Column(String(128))
    city = Column(String(64))
    country = Column(String(64))
    match_date = Column(DateTime(timezone=True), nullable=False)
    toss_winner = Column(String(64))
    toss_decision = Column(TossDecisionEnum)
    is_day_night = Column(Boolean, default=True)
    avg_first_innings_score = Column(Float)
    pace_wicket_pct = Column(Float)
    spin_wicket_pct = Column(Float)
    final_score_team_a = Column(Integer)
    final_score_team_b = Column(Integer)
    winner = Column(String(64))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    is_active = Column(Boolean, default=True)

    # Relationships
    deliveries = relationship("BallByBall", back_populates="match", lazy="dynamic")
    telemetry = relationship("SensorTelemetry", back_populates="match", lazy="dynamic")
    impact_subs = relationship("ImpactSub", back_populates="match", lazy="dynamic")

    def __repr__(self) -> str:
        return f"<MatchContext {self.match_id}: {self.team_a} vs {self.team_b}>"


# ── Table 2: fact_ball_by_ball ─────────────────────────────────────────────

class BallByBall(Base):
    """
    Fact table: one row per legal delivery.

    Stores raw + derived features for model training and backtesting.
    Partitioned conceptually by match_id (use pg_partman in production
    for time-based partitioning at ~1M rows/month scale).
    """
    __tablename__ = "fact_ball_by_ball"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    match_id = Column(
        String(64),
        ForeignKey("dim_match_context.match_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    innings = Column(InningsEnum, nullable=False)
    over_number = Column(Integer, nullable=False)      # 1-20
    ball_number = Column(Integer, nullable=False)       # 1-6 (legal deliveries)
    batter_id = Column(String(64), nullable=False, index=True)
    bowler_id = Column(String(64), nullable=False, index=True)
    non_striker_id = Column(String(64))
    outcome = Column(OutcomeEnum, nullable=False)
    runs_off_bat = Column(Integer, default=0)
    extras = Column(Integer, default=0)
    is_wicket = Column(Boolean, default=False)
    wicket_type = Column(String(32))                   # caught/bowled/lbw/...
    fielder_id = Column(String(64))
    batter_elo_vs_pace = Column(Float)
    batter_elo_vs_spin = Column(Float)
    bowler_elo_vs_rhb = Column(Float)
    bowler_elo_vs_lhb = Column(Float)
    phase = Column(String(16))                          # powerplay/middle/death
    hmm_state = Column(String(32))                     # HMM inferred game state
    cumulative_runs = Column(Integer)
    cumulative_wickets = Column(Integer)
    dew_active = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    match = relationship("MatchContext", back_populates="deliveries")

    __table_args__ = (
        Index("idx_bbb_match_over", "match_id", "over_number"),
        Index("idx_bbb_batter", "batter_id"),
        Index("idx_bbb_bowler", "bowler_id"),
    )

    def __repr__(self) -> str:
        return (f"<BallByBall {self.match_id} "
                f"inn{self.innings} ov{self.over_number}.{self.ball_number} "
                f"→ {self.outcome}>")


# ── Table 3: fact_impact_subs ──────────────────────────────────────────────

class ImpactSub(Base):
    """
    Fact table: impact player substitutions and late-swap events.

    Captures both Dream11 pre-match lineup changes and tactical
    mid-match impact substitutions (when the format allows them).
    Used to train and evaluate the ImpactPlayerModel.
    """
    __tablename__ = "fact_impact_subs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    match_id = Column(
        String(64),
        ForeignKey("dim_match_context.match_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    over_number = Column(Integer, nullable=False)
    player_out_id = Column(String(64), nullable=False, index=True)
    player_in_id = Column(String(64), nullable=False, index=True)
    player_out_role = Column(PlayerRoleEnum)
    player_in_role = Column(PlayerRoleEnum)
    team = Column(String(64))
    reason = Column(String(128))                     # injury/tactical/strategy
    toss_decision = Column(TossDecisionEnum)
    humidity_pct = Column(Float)
    wicket_count_at_sub = Column(Integer)
    runs_at_sub = Column(Integer)
    # Outcome: did the substitution improve team performance?
    sub_impact_runs = Column(Float)                  # runs scored/conceded after sub
    sub_impact_wickets = Column(Integer)
    was_drl_recommended = Column(Boolean, default=False)
    was_adopted = Column(Boolean, default=False)     # did D11 lineup include player_in?
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    match = relationship("MatchContext", back_populates="impact_subs")

    __table_args__ = (
        Index("idx_impact_match_over", "match_id", "over_number"),
    )


# ── Table 4: sensor_telemetry_log ─────────────────────────────────────────

class SensorTelemetry(Base):
    """
    Sensor readings from the micro-climate pipeline.

    One row per over per match. Kafka consumer writes to this table
    via the MicroClimateEngine.ingest_kafka_reading() callback.
    Complements the Redis Sorted Set cache (Redis = hot path,
    PostgreSQL = cold storage and model retraining).
    """
    __tablename__ = "sensor_telemetry_log"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    match_id = Column(
        String(64),
        ForeignKey("dim_match_context.match_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    over_number = Column(Integer)
    recorded_at = Column(DateTime(timezone=True), nullable=False)
    humidity_pct = Column(Float, nullable=False)
    wind_speed_kmh = Column(Float, nullable=False)
    temperature_c = Column(Float, nullable=False)
    pitch_moisture = Column(Float)                  # 0-1 estimated
    dew_forecast_severity = Column(SeverityEnum, default="none")
    dew_onset_over = Column(Integer)                # predicted over
    dew_onset_probability = Column(Float)
    spinner_penalty = Column(Float, default=1.0)
    chaser_bonus = Column(Float, default=1.0)
    pace_death_bonus = Column(Float, default=1.0)
    source = Column(String(32))                     # "live_api" | "kafka" | "default"
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    match = relationship("MatchContext", back_populates="telemetry")

    __table_args__ = (
        Index("idx_telemetry_match_over", "match_id", "over_number"),
    )


# ── Table 5: player_biomechanics ──────────────────────────────────────────

class PlayerBiomechanics(Base):
    """
    Biomechanics sensor data per delivery — semi-structured JSONB.

    The `metrics` JSONB column stores arbitrary sensor payloads:
      {
        "bat_speed_kmh": 112.3,
        "contact_quality_index": 0.84,
        "footwork_lateral_cm": 12,
        "wrist_angle_deg": 45,
        "back_foot_trigger_ms": 230
      }

    GIN index enables efficient JSONB key-value queries:
      WHERE metrics @> '{"bat_speed_kmh": {"$gt": 100}}'

    This table is also used to train the ImpactPlayerModel XGBoost
    classifier (features extracted from metrics at the time of substitution).
    """
    __tablename__ = "player_biomechanics"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    match_id = Column(String(64), nullable=False, index=True)
    player_id = Column(String(64), nullable=False, index=True)
    player_name = Column(String(128))
    over_number = Column(Integer)
    ball_number = Column(Integer)
    innings = Column(InningsEnum)
    recorded_at = Column(DateTime(timezone=True), nullable=False)
    # Core biomechanics scalar columns (for indexed queries)
    bat_speed_kmh = Column(Float)
    contact_quality_index = Column(Float)       # 0-1
    # Semi-structured additional metrics
    metrics = Column(JSONB, nullable=False, default=dict)
    kafka_offset = Column(Integer)              # for deduplication
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("idx_bio_player_match", "player_id", "match_id"),
        Index(
            "idx_bio_metrics_gin",
            "metrics",
            postgresql_using="gin",
        ),
    )

    def __repr__(self) -> str:
        return (f"<PlayerBiomechanics {self.player_id} "
                f"match={self.match_id} ov{self.over_number}>")


# ── Session context manager ────────────────────────────────────────────────

def get_db():
    """
    FastAPI dependency / context manager for database sessions.

    Usage in FastAPI:
      @app.get("/matches")
      def list_matches(db: Session = Depends(get_db)):
          return db.query(MatchContext).all()
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_all_tables() -> None:
    """Create all tables. Safe to run multiple times (CREATE IF NOT EXISTS)."""
    Base.metadata.create_all(bind=engine)


def drop_all_tables() -> None:
    """Drop all tables. DESTRUCTIVE — use only in test environments."""
    Base.metadata.drop_all(bind=engine)
