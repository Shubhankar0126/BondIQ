"""Gradient-boosted quantile regression for lower/upper spread estimates."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def fit_quantile_pair(X, y, coverage: float, seed: int):
    a = (1 - coverage) / 2
    return tuple(HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=40, random_state=seed).fit(X, y) for q in (a, 1 - a))


def predict_pair(pair, X) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = pair[0].predict(X), pair[1].predict(X)
    return np.minimum(lo, hi), np.maximum(lo, hi)   # repair quantile crossing
