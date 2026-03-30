"""Central configuration — reads from environment / .env file."""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Redis ──────────────────────────────────────────────────────────────────
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))
REDIS_TTL = int(os.getenv("REDIS_TTL", 3600))          # seconds

# ── Database ───────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://user:password@localhost:5432/dream11",
)

# ── Live cricket API ───────────────────────────────────────────────────────
CRICKET_API_KEY = os.getenv("CRICKET_API_KEY", "")
CRICKET_API_BASE = os.getenv("CRICKET_API_BASE", "https://api.roanuz.com/v5/cricket")
CRICKET_WS_URL = os.getenv("CRICKET_WS_URL", "")

# ── Simulation ─────────────────────────────────────────────────────────────
MONTE_CARLO_ITERATIONS = int(os.getenv("MONTE_CARLO_ITERATIONS", 10_000))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))

# ── Optimizer ──────────────────────────────────────────────────────────────
SALARY_BUDGET = float(os.getenv("SALARY_BUDGET", 100.0))   # credits
TEAM_SIZE = 11
MAX_FOREIGN_PLAYERS = 4
RISK_LAMBDA_HEAD2HEAD = float(os.getenv("RISK_LAMBDA_H2H", 0.05))
RISK_LAMBDA_GRAND_LEAGUE = float(os.getenv("RISK_LAMBDA_GL", 0.001))

# Role limits  (min, max)
ROLE_LIMITS = {
    "WK":   (1, 4),
    "BAT":  (3, 6),
    "AR":   (1, 4),
    "BOWL": (3, 6),
}

# ── API server ─────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "change-me-in-production")
