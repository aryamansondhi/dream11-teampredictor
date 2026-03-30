"""
Tests for PostgreSQL SQLAlchemy schema definitions.
Tests validate ORM model structure and column definitions.
PostgreSQL-specific types (JSONB, UUID, custom ENUMs) are tested
by inspecting the schema metadata rather than running against a live DB.
"""
import uuid
from datetime import datetime

import pytest


class TestSchemaImports:
    """Test that all ORM models import correctly."""

    def test_import_base(self):
        from src.db.schema import Base, engine, SessionLocal
        assert Base is not None

    def test_import_match_context(self):
        from src.db.schema import MatchContext
        assert MatchContext.__tablename__ == "dim_match_context"

    def test_import_ball_by_ball(self):
        from src.db.schema import BallByBall
        assert BallByBall.__tablename__ == "fact_ball_by_ball"

    def test_import_impact_sub(self):
        from src.db.schema import ImpactSub
        assert ImpactSub.__tablename__ == "fact_impact_subs"

    def test_import_sensor_telemetry(self):
        from src.db.schema import SensorTelemetry
        assert SensorTelemetry.__tablename__ == "sensor_telemetry_log"

    def test_import_player_biomechanics(self):
        from src.db.schema import PlayerBiomechanics
        assert PlayerBiomechanics.__tablename__ == "player_biomechanics"

    def test_all_five_tables_defined(self):
        from src.db.schema import Base
        table_names = set(Base.metadata.tables.keys())
        expected = {
            "dim_match_context",
            "fact_ball_by_ball",
            "fact_impact_subs",
            "sensor_telemetry_log",
            "player_biomechanics",
        }
        assert expected.issubset(table_names)


class TestColumnDefinitions:
    """Validate column names and properties via metadata inspection."""

    def test_match_context_columns(self):
        from src.db.schema import MatchContext
        cols = {c.name for c in MatchContext.__table__.columns}
        required = {"match_id", "team_a", "team_b", "venue_id",
                    "toss_winner", "toss_decision", "is_day_night",
                    "created_at", "is_active"}
        assert required.issubset(cols)

    def test_ball_by_ball_columns(self):
        from src.db.schema import BallByBall
        cols = {c.name for c in BallByBall.__table__.columns}
        required = {"match_id", "innings", "over_number", "ball_number",
                    "batter_id", "bowler_id", "outcome", "is_wicket",
                    "phase", "hmm_state"}
        assert required.issubset(cols)

    def test_sensor_telemetry_columns(self):
        from src.db.schema import SensorTelemetry
        cols = {c.name for c in SensorTelemetry.__table__.columns}
        required = {"match_id", "over_number", "humidity_pct",
                    "wind_speed_kmh", "dew_forecast_severity",
                    "spinner_penalty", "chaser_bonus", "source"}
        assert required.issubset(cols)

    def test_player_biomechanics_has_jsonb(self):
        from src.db.schema import PlayerBiomechanics
        from sqlalchemy.dialects.postgresql import JSONB
        col_types = {c.name: type(c.type) for c in PlayerBiomechanics.__table__.columns}
        assert col_types.get("metrics") == JSONB

    def test_impact_sub_columns(self):
        from src.db.schema import ImpactSub
        cols = {c.name for c in ImpactSub.__table__.columns}
        required = {"match_id", "over_number", "player_out_id", "player_in_id",
                    "reason", "was_drl_recommended", "was_adopted"}
        assert required.issubset(cols)

    def test_ball_by_ball_indexes(self):
        from src.db.schema import BallByBall
        index_names = {i.name for i in BallByBall.__table__.indexes}
        assert any("match" in n and "over" in n for n in index_names)

    def test_biomechanics_gin_index(self):
        from src.db.schema import PlayerBiomechanics
        index_names = {i.name for i in PlayerBiomechanics.__table__.indexes}
        assert any("gin" in n for n in index_names)

    def test_match_context_relationships(self):
        from src.db.schema import MatchContext
        rel_names = {r.key for r in MatchContext.__mapper__.relationships}
        assert "deliveries" in rel_names
        assert "telemetry" in rel_names
        assert "impact_subs" in rel_names


class TestModelInstantiation:
    """Test that ORM objects can be instantiated without a DB connection."""

    def test_match_context_instantiate(self):
        from src.db.schema import MatchContext
        mc = MatchContext(
            match_id="test_001",
            team_a="Mumbai Indians",
            team_b="Chennai Super Kings",
            venue_id="wankhede",
            match_date=datetime.now(),
        )
        assert mc.match_id == "test_001"
        assert mc.team_a == "Mumbai Indians"

    def test_ball_by_ball_instantiate(self):
        from src.db.schema import BallByBall
        ball = BallByBall(
            match_id="test_001",
            innings="1",
            over_number=5,
            ball_number=3,
            batter_id="bat_001",
            bowler_id="bowl_001",
            outcome="6",
            runs_off_bat=6,
            is_wicket=False,
            phase="middle",
        )
        assert ball.outcome == "6"
        assert ball.phase == "middle"

    def test_sensor_telemetry_instantiate(self):
        from src.db.schema import SensorTelemetry
        sensor = SensorTelemetry(
            match_id="test_001",
            over_number=10,
            recorded_at=datetime.now(),
            humidity_pct=85.0,
            wind_speed_kmh=7.0,
            temperature_c=27.0,
            dew_forecast_severity="heavy",
        )
        assert sensor.humidity_pct == 85.0

    def test_player_biomechanics_instantiate(self):
        from src.db.schema import PlayerBiomechanics
        bio = PlayerBiomechanics(
            match_id="test_001",
            player_id="bat_001",
            recorded_at=datetime.now(),
            bat_speed_kmh=115.0,
            contact_quality_index=0.91,
            metrics={"bat_speed_kmh": 115.0, "footwork_lateral_cm": 10},
        )
        assert bio.bat_speed_kmh == 115.0
        assert bio.metrics["footwork_lateral_cm"] == 10

    def test_impact_sub_instantiate(self):
        from src.db.schema import ImpactSub
        sub = ImpactSub(
            match_id="test_001",
            over_number=6,
            player_out_id="bat_007",
            player_in_id="bowl_012",
            was_drl_recommended=True,
            was_adopted=False,
        )
        assert sub.was_drl_recommended is True

    def test_match_context_repr(self):
        from src.db.schema import MatchContext
        mc = MatchContext(
            match_id="repr_test",
            team_a="Mumbai",
            team_b="Chennai",
            venue_id="wankhede",
            match_date=datetime.now(),
        )
        rep = repr(mc)
        assert "repr_test" in rep or "Mumbai" in rep

    def test_ball_by_ball_repr(self):
        from src.db.schema import BallByBall
        ball = BallByBall(
            match_id="m1", innings="1", over_number=1,
            ball_number=1, batter_id="b1", bowler_id="bl1",
            outcome="4", phase="powerplay",
        )
        rep = repr(ball)
        assert "m1" in rep or "4" in rep

    def test_biomechanics_repr(self):
        from src.db.schema import PlayerBiomechanics
        bio = PlayerBiomechanics(
            match_id="m1", player_id="p1",
            recorded_at=datetime.now(),
            metrics={},
        )
        rep = repr(bio)
        assert "m1" in rep or "p1" in rep
