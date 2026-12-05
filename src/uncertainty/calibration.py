"""Empirical calibration measurements on held-out data."""
from __future__ import annotations

import numpy as np


def interval_metrics(y, lo, hi) -> dict:
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return {"n": int(y.size), "coverage": float(np.mean((y >= lo) & (y <= hi))),
            "mean_width": float(np.mean(hi - lo)), "median_width": float(np.median(hi - lo)),
            "below": float(np.mean(y < lo)), "above": float(np.mean(y > hi))}


def cluster_bootstrap_coverage(covered, groups, seed: int = 0, reps: int = 1000) -> list[float]:
    """95% bootstrap range of coverage resampling whole issuers (observations are not independent)."""
    covered, groups = np.asarray(covered, float), np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    hits, size = np.bincount(inv, covered), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, size.size, (reps, size.size))
    r = hits[pick].sum(1) / size[pick].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
