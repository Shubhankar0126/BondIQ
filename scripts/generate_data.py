"""Generate the SYNTHETIC sample dataset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config.settings import BONDS_CSV, CURVES_CSV, SEED  # noqa: E402
from src.datagen.synthetic import generate  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--bonds", type=int, default=1400)
    ap.add_argument("--issuers", type=int, default=220)
    a = ap.parse_args()
    obs, curves = generate(a.seed, a.issuers, a.bonds)
    BONDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    obs.to_csv(BONDS_CSV, index=False)
    curves.to_csv(CURVES_CSV, index=False)
    print(f"SYNTHETIC data: {len(obs)} observations, {obs.bond_id.nunique()} bonds -> {BONDS_CSV}")
