"""Split conformal prediction.

Given n calibration scores, the (1-alpha) threshold is the k-th smallest score with
k = ceil((n+1)(1-alpha)). If calibration and test points are exchangeable this gives
marginal coverage >= 1-alpha. It is NOT a per-bond guarantee and it does NOT hold
under arbitrary distribution shift. These are prediction intervals for the next
observed spread/price, not confidence intervals for a model parameter.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    s = np.sort(np.asarray(scores, float))
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("calibration scores must be non-empty and finite")
    k = math.ceil((s.size + 1) * coverage - 1e-9)
    return float("inf") if k > s.size else float(s[k - 1])


def normalized_scores(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return np.abs(y - mu) / sigma


def cqr_scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Conformalized quantile regression score (Romano, Patterson, Candes 2019)."""
    return np.maximum(lo - y, y - hi)
