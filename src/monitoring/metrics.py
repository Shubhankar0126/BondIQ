"""Performance tracking once realised prices (labels) are available."""
from __future__ import annotations

import pandas as pd


def by_month(frame: pd.DataFrame) -> list[dict]:
    """frame needs observation_date, actual, predicted (per 100 face), covered (bool)."""
    out = []
    for month, g in frame.groupby(frame.observation_date.dt.strftime("%Y-%m")):
        err = g.predicted - g.actual
        out.append({"month": month, "n": int(len(g)), "mae": float(err.abs().mean()),
                    "rmse": float((err**2).mean() ** 0.5), "coverage_90": float(g.covered.mean())})
    return out
