"""Immutable, thread-safe wrapper around a trained bundle."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..preprocessing.feature_engineering import FEATURES
from ..uncertainty.conformal import conformal_quantile


class ModelBundle:
    def __init__(self, data: dict):
        self.d = data

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        if not Path(path).exists():
            raise FileNotFoundError(f"no trained model at {path}; run scripts/train_model.py")
        return cls(joblib.load(path))   # only load artifacts you built: joblib is pickle-based

    def __getattr__(self, name):
        try:
            return self.__dict__["d"][name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def predict(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        X = pd.DataFrame(rows)[FEATURES].astype(float)
        mu = self.d["model"].predict(X)
        sigma = np.maximum(self.d["sigma_model"].predict(X), self.d["sigma_floor"])
        return mu, sigma

    def threshold(self, group: str, level: float) -> float:
        return conformal_quantile(self.d["scores"][group], level)
