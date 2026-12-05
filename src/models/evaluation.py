"""Error metrics in spread (bps) and price (per 100 face) space."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..valuation.bond_pricing import YIELD_CAP, YIELD_FLOOR, clean_price


def regression_metrics(y, pred) -> dict:
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": float(r2_score(y, pred))}


def price_per_100(frame, schedules, spread) -> np.ndarray:
    out = []
    for rf, s, sch, f, face in zip(frame.rf_rate, spread, schedules, frame.coupon_frequency, frame.face_value):
        y = float(np.clip(rf + s, YIELD_FLOOR + 1e-6, YIELD_CAP))
        out.append(clean_price(sch, y, int(f)) / face * 100)
    return np.array(out)


def evaluate(frame, schedules, pred) -> dict:
    return {"spread_bps": regression_metrics(frame.spread.to_numpy() * 1e4, np.asarray(pred) * 1e4),
            "price_per_100": regression_metrics(frame.market_price / frame.face_value * 100,
                                                price_per_100(frame, schedules, pred))}
