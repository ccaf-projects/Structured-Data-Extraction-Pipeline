import os
from dotenv import load_dotenv

load_dotenv()

# Which LLM runs extraction: "openai" or "anthropic"
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai").strip().lower()

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")
OPENAI_BATCH_MODEL: str = os.getenv("OPENAI_BATCH_MODEL", "gpt-4o-mini")

# The Anthropic SDK resolves credentials itself: ANTHROPIC_API_KEY or an `ant auth login` profile.
ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
ANTHROPIC_BATCH_MODEL: str = os.getenv("ANTHROPIC_BATCH_MODEL", "claude-opus-5-5")
ANTHROPIC_EFFORT: str = os.getenv("ANTHROPIC_EFFORT", "medium")  # low | medium | high | xhigh | max
ANTHROPIC_MAX_TOKENS: int = 16000

DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://localhost/extraction_pipeline")
REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

MAX_RETRIES: int = 3
MAX_TOKENS_PER_CHUNK: int = 6000
BATCH_SIZE: int = 100
BATCH_POLL_INTERVAL_SECS: int = 10
BATCH_POLL_MAX_SECS: int = 60
BATCH_POLL_TIMEOUT_SECS: int = 25 * 60 * 60  # completion_window is 24h; allow finalizing

CONFIDENCE_AUTO_APPROVE: float = 0.90
CONFIDENCE_QA_SAMPLE: float = 0.65

SLA_TARGET_P95_SECS: int = 30

# Review queue writes: attempts before parking the item in Postgres, and the first
# backoff (doubled each retry).
QUEUE_WRITE_ATTEMPTS: int = 3
QUEUE_RETRY_BACKOFF_SECS: float = 0.2

# overall confidence = min of these fields' scores (validation/orchestrator.py::compute_overall)
CRITICAL_FIELDS: list[str] = ["invoice_total", "document_type", "author"]

# Calibration report (routing/calibration.py): suggest the lowest auto-approve threshold
# at which reviewed critical-field scores were right at least this often, on enough samples.
CALIBRATION_TARGET_ACCURACY: float = 0.98
CALIBRATION_MIN_SAMPLES: int = 30
CALIBRATION_BUCKETS: list[float] = [0.0, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0]
