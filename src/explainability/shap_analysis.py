"""SHAP (TreeExplainer) attribution of the served model's spread prediction.

Contributions are additive in spread (bps): base value + sum = prediction.
Price effects reprice the bond after adding contributions one at a time, largest
first; they add up exactly but each depends on that ordering.
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import shap

from ..preprocessing.feature_engineering import FEATURES
from ..valuation.valuation_engine import ValuationEngine


class Explainer:
    def __init__(self, engine: ValuationEngine):
        self.engine = engine
        self._explainer = shap.TreeExplainer(engine.bundle.model)
        self._lock = threading.Lock()
        self._global: list[dict] | None = None

    def _values(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        with self._lock:
            values = self._explainer.shap_values(X)
            return np.asarray(values), float(np.ravel(self._explainer.expected_value)[0])

    def explain(self, bond: dict) -> dict:
        p = self.engine.prepare(bond)
        X = pd.DataFrame([p["features"]])[FEATURES].astype(float)
        values, base = self._values(X)
        phi = values[0]
        mu = float(self.engine.bundle.model.predict(X)[0])
        order = np.argsort(-np.abs(phi))
        running, price = base, self.engine.price(p, base)
        start_price = price
        rows = []
        for i in order:
            running += phi[i]
            new = self.engine.price(p, running)
            v = float(X.iloc[0, i])
            rows.append({"feature": FEATURES[i], "value": v if np.isfinite(v) else None,
                         "spread_bps": float(phi[i]) * 1e4, "price_effect": new - price})
            price = new
        valuation = self.engine.value(bond)
        baseline = valuation["methods"]["deterministic_baseline"]
        return {"bond_id": p["bond"]["bond_id"], "base_spread_bps": base * 1e4, "predicted_spread_bps": mu * 1e4,
                "additivity_error_bps": abs(base + phi.sum() - mu) * 1e4,
                "price_at_base_spread": start_price, "model_price": self.engine.price(p, mu),
                "contributions": rows,
                "top_spread_increasing": [r for r in rows if r["spread_bps"] > 0][:5],
                "top_spread_decreasing": [r for r in rows if r["spread_bps"] < 0][:5],
                "baseline": {"price": baseline["value"], "spread_bps": baseline["spread_bps"],
                             "model_minus_baseline_price": valuation["estimated_fair_value"] - baseline["value"],
                             "model_minus_baseline_spread_bps": mu * 1e4 - baseline["spread_bps"]},
                "note": "A positive spread contribution lowers price. SHAP describes the model, not causality."}

    def global_importance(self, sample: int = 500) -> list[dict]:
        if self._global is None:
            ref = self.engine.bundle.reference
            values, _ = self._values(ref.sample(min(sample, len(ref)), random_state=0).astype(float))
            mean = np.abs(values).mean(0) * 1e4
            self._global = [{"feature": FEATURES[i], "mean_abs_spread_bps": float(mean[i])} for i in np.argsort(-mean)]
        return self._global
