"""Train, calibrate and save the model bundle."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import settings as s  # noqa: E402
from src.models.training import train  # noqa: E402

if __name__ == "__main__":
    s.setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=s.BONDS_CSV)
    ap.add_argument("--curves", type=Path, default=s.CURVES_CSV)
    ap.add_argument("--seed", type=int, default=s.SEED)
    a = ap.parse_args()
    m = train(a.data, a.curves, s.BUNDLE_PATH, s.METRICS_PATH, a.seed)
    print(m["meta"]["model_version"], m["timings_seconds"])
