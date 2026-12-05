"""Record validation. Three classes of problem are kept distinct:

* CRITICAL  - a required valuation input is missing           -> row rejected
* INVALID   - values are inconsistent or impossible           -> row rejected
* IMPUTABLE - an optional indicator is missing                -> row kept, flagged,
              value left as NaN (never replaced with zero)
Outliers are flagged for review, never silently removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config.settings import SUPPORTED_CURRENCY
from ..valuation.cashflows import DAY_COUNTS, FREQUENCIES

CRITICAL = ["bond_id", "issuer", "face_value", "coupon_rate", "coupon_frequency", "issue_date",
            "maturity_date", "rating", "observation_date", "currency", "day_count"]
OPTIONAL = ["sector", "trades_90d", "bid_ask_bps", "days_since_last_trade", "volume_90d",
            "issue_size", "market_price"]
NUMERIC = ["face_value", "coupon_rate", "coupon_frequency", "market_price", "trades_90d",
           "bid_ask_bps", "days_since_last_trade", "volume_90d", "issue_size"]

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
           "BB+", "BB", "BB-", "B+", "B", "B-", "C", "D"]
_MOODYS = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3",
           "BA1", "BA2", "BA3", "B1", "B2", "B3"]
_PREFIXES = ("CRISIL", "ICRA", "CARE", "IND", "FITCH", "S&P", "MOODY'S", "MOODYS")


def normalize_rating(value: object) -> str | None:
    """Map S&P/Fitch, Indian agency-prefixed and Moody's symbols to one scale. None if unknown."""
    if not isinstance(value, str):
        return None
    s = value.upper().replace("[", " ").replace("]", " ").strip()
    for p in _PREFIXES:
        if s.startswith(p):
            s = s[len(p):].strip(" []:")
            break
    s = s.replace("(SO)", "").replace("(CE)", "").split("/")[0].strip(" []")
    if s in RATINGS:
        return s
    if s in _MOODYS:
        return RATINGS[_MOODYS.index(s)]
    return None


def rating_notch(rating: str) -> int:
    return RATINGS.index(rating) + 1


class ValidationResult:
    def __init__(self, clean: pd.DataFrame, rejected: pd.DataFrame, report: dict):
        self.clean, self.rejected, self.report = clean, rejected, report


def validate_frame(raw: pd.DataFrame) -> ValidationResult:
    missing_cols = [c for c in CRITICAL if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"dataset is missing required columns: {missing_cols}")
    df = raw.copy()
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = np.nan
    df = df.replace(r"^\s*$", np.nan, regex=True)
    reasons: list[list[str]] = [[] for _ in range(len(df))]

    def mark(mask: pd.Series, text: str) -> None:
        for i in np.flatnonzero(mask.to_numpy(bool)):
            reasons[i].append(text)

    for c in CRITICAL:
        mark(df[c].isna(), f"CRITICAL: missing {c}")
    for c in NUMERIC:
        converted = pd.to_numeric(df[c], errors="coerce")
        mark(df[c].notna() & converted.isna(), f"INVALID: non-numeric {c}")
        mark(np.isinf(converted), f"INVALID: infinite {c}")
        df[c] = converted.astype(float)
    for c in ("issue_date", "maturity_date", "observation_date"):
        converted = pd.to_datetime(df[c], errors="coerce", format="ISO8601")
        mark(df[c].notna() & converted.isna(), f"INVALID: unparseable {c} (use YYYY-MM-DD)")
        df[c] = converted
    mark(df.face_value <= 0, "INVALID: face_value must be positive")
    mark((df.coupon_rate < 0) | (df.coupon_rate > 1), "INVALID: coupon_rate must be a decimal in [0,1]")
    mark(df.coupon_frequency.notna() & ~df.coupon_frequency.isin(FREQUENCIES), "INVALID: coupon_frequency")
    mark(df.day_count.notna() & ~df.day_count.isin(DAY_COUNTS), "INVALID: day_count")
    mark(df.maturity_date <= df.issue_date, "INVALID: maturity_date not after issue_date")
    mark(df.observation_date >= df.maturity_date, "INVALID: observation on/after maturity")
    mark(df.observation_date < df.issue_date, "INVALID: observation before issue")
    mark(df.market_price <= 0, "INVALID: market_price must be positive")
    for c in ("trades_90d", "bid_ask_bps", "days_since_last_trade", "volume_90d", "issue_size"):
        mark(df[c] < 0, f"INVALID: negative {c}")
    mark(df.currency.notna() & (df.currency != SUPPORTED_CURRENCY),
         f"INVALID: only {SUPPORTED_CURRENCY} curves are available")
    norm = df.rating.map(normalize_rating)
    mark(df.rating.notna() & norm.isna(), "INVALID: unrecognised credit rating")
    df["rating"] = norm

    exact = raw.duplicated(keep="first")
    mark(exact, "DUPLICATE: identical row")
    key = df.duplicated(["bond_id", "observation_date"], keep=False) & ~exact
    conflict = key & ~raw.duplicated(keep=False)
    mark(conflict, "DUPLICATE: conflicting observations for bond_id and observation_date")

    bad = np.array([bool(r) for r in reasons], dtype=bool)
    rejected = raw.loc[bad].copy()
    rejected["reasons"] = ["; ".join(r) for r in reasons if r]
    clean = df.loc[~bad].copy()
    clean["imputable_missing"] = [
        ",".join(c for c in OPTIONAL if c != "market_price" and pd.isna(v[c]))
        for v in clean[OPTIONAL].to_dict("records")]
    clean["sector"] = clean["sector"].fillna("Unknown")

    # Robust (median/MAD) price-to-face outlier flag within rating
    clean["outlier_flag"] = False
    if clean.market_price.notna().sum() > 20:
        ratio = clean.market_price / clean.face_value
        med = ratio.groupby(clean.rating).transform("median")
        mad = (ratio - med).abs().groupby(clean.rating).transform("median")
        clean["outlier_flag"] = (((ratio - med).abs() / (1.4826 * mad.replace(0, np.nan))) > 5).fillna(False)

    flat = [r for rs in reasons for r in rs]
    report = {
        "rows_received": int(len(raw)),
        "rows_accepted": int(len(clean)),
        "rows_rejected": int(bad.sum()),
        "critical_missing": sum(r.startswith("CRITICAL") for r in flat),
        "invalid": sum(r.startswith("INVALID") for r in flat),
        "duplicates": sum(r.startswith("DUPLICATE") for r in flat),
        "outliers_flagged": int(clean.outlier_flag.sum()),
        "rows_with_imputable_gaps": int((clean.imputable_missing != "").sum()),
        "missing_by_column": {c: int(raw[c].isna().sum()) for c in raw.columns if raw[c].isna().any()},
        "reason_counts": pd.Series(flat, dtype=object).value_counts().to_dict(),
    }
    return ValidationResult(clean.reset_index(drop=True), rejected.reset_index(drop=True), report)
