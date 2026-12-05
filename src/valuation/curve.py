"""Risk-free zero/par curve snapshots with linear interpolation in tenor (flat extrapolation).

Simplification: the interpolated rate at the bond's remaining maturity is used as the
benchmark, and spread = bond yield - benchmark (a G-spread, not a Z-spread).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


class CurveStore:
    def __init__(self, frame: pd.DataFrame):
        f = frame.copy()
        f["date"] = pd.to_datetime(f["date"])
        f = f.drop_duplicates("date").sort_values("date")
        cols = [c for c in f.columns if c != "date"]
        self.tenors = np.array([float(c.removeprefix("t")) for c in cols])
        order = np.argsort(self.tenors)
        self.tenors = self.tenors[order]
        self.rates = f[cols].to_numpy(float)[:, order]
        self.dates = f["date"].to_numpy()
        if len(f) == 0 or not np.isfinite(self.rates).all():
            raise ValueError("curve data is empty or has missing rates")

    def _row(self, as_of: date) -> np.ndarray:
        """Latest curve on or before as_of (never a future curve)."""
        i = int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(as_of)), side="right")) - 1
        if i < 0:
            raise ValueError(f"no curve available on or before {as_of}")
        return self.rates[i]

    def rate(self, as_of: date, tenor: float) -> float:
        return float(np.interp(tenor, self.tenors, self._row(as_of)))

    def slope(self, as_of: date) -> float:
        return self.rate(as_of, 10.0) - self.rate(as_of, 2.0)

    def latest_date(self) -> date:
        return pd.Timestamp(self.dates[-1]).date()
