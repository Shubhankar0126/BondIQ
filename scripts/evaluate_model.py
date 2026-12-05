"""Print the measured held-out results from the last training run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config.settings import METRICS_PATH  # noqa: E402

m = json.loads(METRICS_PATH.read_text())
print("rows", m["meta"]["split_rows"], "\ndates", m["meta"]["split_dates"], "\nissuers", m["meta"]["issuers"])
print(f"\n{'model':18}{'split':13}{'MAEbps':>8}{'RMSEbps':>9}{'R2':>7}{'pxMAE':>8}{'pxRMSE':>8}{'pxR2':>7}")
for name, splits in m["comparison"].items():
    for k, v in splits.items():
        a, b = v["spread_bps"], v["price_per_100"]
        print(f"{name:18}{k:13}{a['mae']:8.2f}{a['rmse']:9.2f}{a['r2']:7.3f}{b['mae']:8.3f}{b['rmse']:8.3f}{b['r2']:7.3f}")
print()
for lvl, groups in m["uncertainty"].items():
    for g, res in groups.items():
        for name, r in res.items():
            if name == "n_calibration":
                continue
            lo, hi = r["coverage_issuer_bootstrap_95"]
            print(f"{lvl} {g:7}{name:31}cov={r['coverage']:.3f} [{lo:.3f},{hi:.3f}] width={r['mean_width']:.1f}bps px={r['mean_price_width_per_100']:.2f} ntest={r['n']} ncal={res['n_calibration']}")
print("\ntimings", m["timings_seconds"], "\nwarnings", m["meta"]["calibration_warnings"])
