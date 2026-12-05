"""Liquidity stress. Severity s in [0, 0.95] transforms the observed indicators:

    trades, volume         x (1 - s)
    bid-ask spread         / (1 - s)
    days since last trade  (d + 1) / (1 - s) - 1

The stressed fair value re-runs the trained model, whose monotonic constraints make
spread non-decreasing as these indicators worsen, then re-discounts the cash flows.
No separate discount is invented. Because the model is tree-based the response is
step-like and can be zero. The extra half bid-ask exit cost
P * 0.5 * (BA_stressed - BA_base) / 10000 is reported separately and is NOT added to
fair value (that would double count the model's liquidity premium).
"""
from __future__ import annotations

import numpy as np

DEFAULT_LEVELS = (0.10, 0.20, 0.30, 0.50)


def stress_features(f: dict, s: float) -> dict:
    if not 0 <= s <= 0.95:
        raise ValueError("severity must be between 0 and 0.95")
    out = dict(f)
    if np.isfinite(f["trades_90d"]):
        out["trades_90d"] = f["trades_90d"] * (1 - s)
    if np.isfinite(f["log_volume_90d"]):
        out["log_volume_90d"] = float(np.log1p(np.expm1(f["log_volume_90d"]) * (1 - s)))
    if np.isfinite(f["bid_ask_bps"]):
        out["bid_ask_bps"] = f["bid_ask_bps"] / (1 - s)
    if np.isfinite(f["days_since_last_trade"]):
        out["days_since_last_trade"] = (f["days_since_last_trade"] + 1) / (1 - s) - 1
    return out
