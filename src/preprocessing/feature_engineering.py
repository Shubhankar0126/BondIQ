"""Feature construction shared verbatim by training and inference.

The observed price/yield of the row being valued is never a feature: it only creates
the training label `spread` (observed yield minus benchmark rate).
Duration is evaluated at the benchmark yield so that it does not leak the label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..valuation.bond_pricing import risk_measures, yield_from_clean
from ..valuation.cashflows import build_schedule
from ..valuation.comparable_analysis import ComparablePool
from ..valuation.curve import CurveStore
from .validation import rating_notch

SECTORS = ["Banking", "NBFC", "Power", "Infrastructure", "Manufacturing", "RealEstate",
           "Telecom", "PSU", "Unknown"]
FEATURES = ["coupon_rate", "coupon_frequency", "ttm", "age", "duration", "notch", "sector_code",
            "rf_rate", "curve_slope", "log_issue_size", "trades_90d", "bid_ask_bps",
            "days_since_last_trade", "log_volume_90d", "comp_spread", "comp_dispersion", "comp_count"]
# +1: spread may only rise with the feature; -1: only fall. Keeps stress/rating responses coherent.
MONOTONE = {"notch": 1, "bid_ask_bps": 1, "days_since_last_trade": 1,
            "trades_90d": -1, "log_volume_90d": -1, "comp_spread": 1}


def bond_features(row: dict, curves: CurveStore) -> tuple[dict, object]:
    """Instrument-level features for one bond on its observation date."""
    as_of = pd.Timestamp(row["observation_date"]).date()
    issue = pd.Timestamp(row["issue_date"]).date()
    maturity = pd.Timestamp(row["maturity_date"]).date()
    freq = int(row["coupon_frequency"])
    sched = build_schedule(row["face_value"], row["coupon_rate"], freq, issue, maturity, as_of, row["day_count"])
    ttm = (maturity - as_of).days / 365.25
    rf = curves.rate(as_of, ttm)
    sector = row.get("sector") if row.get("sector") in SECTORS else "Unknown"
    num = lambda k: float(row[k]) if row.get(k) is not None and pd.notna(row.get(k)) else np.nan
    size, vol = num("issue_size"), num("volume_90d")
    feats = {
        "coupon_rate": float(row["coupon_rate"]), "coupon_frequency": freq, "ttm": ttm,
        "age": (as_of - issue).days / 365.25,
        "duration": risk_measures(sched, rf, freq).modified_duration,
        "notch": rating_notch(row["rating"]), "sector_code": SECTORS.index(sector),
        "rf_rate": rf, "curve_slope": curves.slope(as_of),
        "log_issue_size": np.log(size) if size > 0 else np.nan,
        "trades_90d": num("trades_90d"), "bid_ask_bps": num("bid_ask_bps"),
        "days_since_last_trade": num("days_since_last_trade"),
        "log_volume_90d": np.log1p(vol), "sector": sector,
    }
    return feats, sched


def add_instrument_features(df: pd.DataFrame, curves: CurveStore) -> pd.DataFrame:
    """Instrument features plus the label for rows that carry a market price."""
    out = []
    for row in df.to_dict("records"):
        feats, sched = bond_features(row, curves)
        spread = ytm = np.nan
        if pd.notna(row.get("market_price")):
            try:
                ytm = yield_from_clean(sched, row["market_price"], feats["coupon_frequency"])
                spread = ytm - feats["rf_rate"]
            except ValueError:
                pass
        out.append({**row, **feats, "ytm": ytm, "spread": spread})
    return pd.DataFrame(out)


def add_comparable_features(df: pd.DataFrame, pool: ComparablePool) -> pd.DataFrame:
    comps = []
    for r in df.itertuples():
        c = pool.query(r.observation_date, r.bond_id, r.issuer, r.sector, r.notch, r.ttm)
        c.pop("index"), c.pop("comp_distance")
        comps.append(c)
    return df.drop(columns=["comp_spread", "comp_dispersion", "comp_count"], errors="ignore").join(
        pd.DataFrame(comps, index=df.index))
