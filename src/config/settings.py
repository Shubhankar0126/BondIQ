"""Central configuration. Every tunable constant lives here."""
from __future__ import annotations

import logging
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("BONDIQ_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("BONDIQ_MODEL_DIR", ROOT / "models"))
BONDS_CSV = DATA_DIR / "sample" / "observations.csv"
CURVES_CSV = DATA_DIR / "sample" / "curves.csv"
BUNDLE_PATH = MODEL_DIR / "trained" / "bundle.joblib"
METRICS_PATH = MODEL_DIR / "metadata" / "metrics.json"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'bondiq.db'}")

SEED = 42
COVERAGE_LEVELS = (0.80, 0.90, 0.95)
MIN_CALIBRATION = 200          # below this a calibration warning is attached
COMPARABLE_LOOKBACK_DAYS = 120
COMPARABLE_K = 15
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_BATCH = 500
SUPPORTED_CURRENCY = "INR"


def setup_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )
