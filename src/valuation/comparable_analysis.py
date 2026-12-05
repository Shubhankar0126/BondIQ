"""Point-in-time comparable bond analysis.

For a target bond valued on date D, only observations strictly before D (within the
lookback window) of *other* bonds in the reference pool are eligible. Distance is
|rating notches|/1.5 + |maturity years|/3 + sector mismatch (1.0) - same issuer bonus (0.75).
The comparable spread is the median spread of the K nearest; dispersion is their IQR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config.settings import COMPARABLE_K, COMPARABLE_LOOKBACK_DAYS


class ComparablePool:
    def __init__(self, pool: pd.DataFrame):
        p = pool.sort_values("observation_date").reset_index(drop=True)
        self.dates = p.observation_date.to_numpy("datetime64[D]")
        self.bond = p.bond_id.to_numpy(str)
        self.issuer = p.issuer.to_numpy(str)
        self.sector = p.sector.to_numpy(str)
        self.notch = p.notch.to_numpy(float)
        self.ttm = p.ttm.to_numpy(float)
        self.spread = p.spread.to_numpy(float)
        self.frame = p

    def query(self, as_of, bond_id: str, issuer: str, sector: str, notch: float, ttm: float,
              k: int = COMPARABLE_K) -> dict:
        day = np.datetime64(pd.Timestamp(as_of).date())
        lo = np.searchsorted(self.dates, day - np.timedelta64(COMPARABLE_LOOKBACK_DAYS, "D"), "left")
        hi = np.searchsorted(self.dates, day, "left")
        idx = np.arange(lo, hi)
        idx = idx[self.bond[idx] != bond_id]
        if idx.size == 0:
            return {"comp_spread": np.nan, "comp_dispersion": np.nan, "comp_count": 0,
                    "comp_distance": np.nan, "index": idx}
        d = (np.abs(self.notch[idx] - notch) / 1.5 + np.abs(self.ttm[idx] - ttm) / 3.0
             + (self.sector[idx] != sector) * 1.0 - (self.issuer[idx] == issuer) * 0.75)
        take = np.argsort(d, kind="stable")[:k]
        sel = idx[take]
        s = self.spread[sel]
        return {"comp_spread": float(np.median(s)),
                "comp_dispersion": float(np.subtract(*np.percentile(s, [75, 25]))),
                "comp_count": int((d[take] < 3).sum()),
                "comp_distance": float(d[take].mean()), "index": sel}
