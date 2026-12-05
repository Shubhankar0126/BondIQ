"""Hybrid valuation: ML spread over the benchmark curve, discounted by the DCF engine,
with a normalized split-conformal prediction interval mapped monotonically to price.

Reliability rules (worst applicable status wins)
  Unreliable : 3+ features outside the training range, or no finite interval
  Low        : any feature outside range; price half-width > 5% of value; Very Low
               liquidity; calibration set below minimum
  Moderate   : unseen issuer; fewer than 3 close comparables; half-width > 2.5%;
               proxy-based or partly proxy liquidity; stale curve (> 45 days)
  High       : none of the above
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..config.settings import MIN_CALIBRATION, SUPPORTED_CURRENCY
from ..liquidity.scoring import liquidity_score
from ..models.prediction import ModelBundle
from ..models.training import matrix_predict
from ..preprocessing.feature_engineering import FEATURES, SECTORS, bond_features
from ..preprocessing.validation import normalize_rating
from .bond_pricing import YIELD_CAP, YIELD_FLOOR, clean_price, price_decimal, risk_measures, yield_from_clean
from .comparable_analysis import ComparablePool

ORDER = ["High", "Moderate", "Low", "Unreliable"]


class ValuationEngine:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.pool = ComparablePool(bundle.pool)

    def prepare(self, bond: dict) -> dict:
        """Validate terms and build features. Raises ValueError for unvaluable input."""
        b = dict(bond)
        for k in ("bond_id", "issuer", "face_value", "coupon_rate", "coupon_frequency",
                  "issue_date", "maturity_date", "rating"):
            if b.get(k) is None or (isinstance(b[k], float) and not np.isfinite(b[k])):
                raise ValueError(f"missing critical valuation input: {k}")
        rating = normalize_rating(b["rating"])
        if rating is None:
            raise ValueError(f"unrecognised credit rating: {b['rating']}")
        if rating in ("C", "D"):
            raise ValueError("C/D rated (distressed or defaulted) bonds cannot be valued on a yield basis")
        if (b.get("currency") or SUPPORTED_CURRENCY) != SUPPORTED_CURRENCY:
            raise ValueError(f"only {SUPPORTED_CURRENCY} bonds are supported")
        b["rating"] = rating
        b["day_count"] = b.get("day_count") or "30/360"
        b["observation_date"] = pd.Timestamp(b.get("observation_date") or self.bundle.curves.latest_date())
        feats, sched = bond_features(b, self.bundle.curves)
        comp = self.pool.query(b["observation_date"], b["bond_id"], b["issuer"], feats["sector"],
                               feats["notch"], feats["ttm"])
        index = comp.pop("index")
        feats.update(comp)
        return {"bond": b, "features": feats, "schedule": sched, "comp_index": index}

    @staticmethod
    def price(p: dict, spread: float, rate_shift: float = 0.0) -> float:
        y = p["features"]["rf_rate"] + rate_shift + spread
        y = float(np.clip(y, YIELD_FLOOR + 1e-6, YIELD_CAP))
        return clean_price(p["schedule"], y, p["features"]["coupon_frequency"])

    def out_of_range(self, f: dict) -> list[str]:
        out = []
        for name in FEATURES:
            lo, hi = self.bundle.ranges[name]
            v = f[name]
            tol = 1e-9 + 0.01 * (hi - lo)
            if np.isfinite(v) and not lo - tol <= v <= hi + tol:
                out.append(f"{name}={v:.4g} outside training range [{lo:.4g}, {hi:.4g}]")
        if f["sector"] == SECTORS[-1]:
            out.append("sector unknown to the model")
        return out

    def assemble(self, p: dict, mu: float, sigma: float, level: float, rate_shift: float = 0.0) -> dict:
        b, f = p["bond"], p["features"]
        group = "seen" if b["issuer"] in self.bundle.train_issuers else "unseen"
        n_cal = len(self.bundle.scores[group])
        q = self.bundle.threshold(group, level)
        value = self.price(p, mu, rate_shift)
        finite = bool(np.isfinite(q))
        lower = self.price(p, mu + q * sigma, rate_shift) if finite else None
        upper = self.price(p, mu - q * sigma, rate_shift) if finite else None
        ytm = f["rf_rate"] + rate_shift + mu
        freq = f["coupon_frequency"]
        risk = risk_measures(p["schedule"], ytm, freq)
        liq = liquidity_score(f, self.bundle.volume_ref)
        ood = self.out_of_range(f)
        half = (upper - lower) / 2 / value if finite else float("inf")
        issues: list[tuple[str, str]] = [("Low", "out-of-distribution: " + x) for x in ood]
        if len(ood) >= 3 or not finite:
            issues.append(("Unreliable", "too many unfamiliar inputs or no finite interval"))
        if n_cal < MIN_CALIBRATION:
            issues.append(("Low", f"insufficient calibration data ({n_cal} < {MIN_CALIBRATION})"))
        if half > 0.05:
            issues.append(("Low", f"wide interval (half-width {half:.1%} of value)"))
        elif half > 0.025:
            issues.append(("Moderate", f"interval half-width {half:.1%} of value"))
        if liq["class"] == "Very Low":
            issues.append(("Low", "very low liquidity"))
        if liq["basis"] != "observed":
            issues.append(("Moderate", f"liquidity is {liq['basis']}"))
        if group == "unseen":
            issues.append(("Moderate", "issuer not in training data"))
        if f["comp_count"] < 3:
            issues.append(("Moderate", f"only {f['comp_count']} close comparables"))
        as_of = b["observation_date"].date()
        if (as_of - self.bundle.curves.latest_date()).days > 45:
            issues.append(("Moderate", "benchmark curve is more than 45 days old"))
        stale = (as_of - date.fromisoformat(b.get("indicators_as_of", as_of.isoformat()))).days
        if stale > 45:
            issues.append(("Moderate", f"liquidity indicators are carried forward from {stale} days ago"))
        status = max((s for s, _ in issues), key=ORDER.index, default="High")

        face = float(b["face_value"])
        base_spread = float(matrix_predict(self.bundle.matrix, f["notch"]))
        comp_value = self.price(p, f["comp_spread"], rate_shift) if np.isfinite(f["comp_spread"]) else None
        clean_dec, dirty = price_decimal(p["schedule"], float(np.clip(ytm, YIELD_FLOOR + 1e-6, YIELD_CAP)), freq)
        value = float(clean_dec)          # reported monetary value comes from the Decimal path
        accrued = float(p["schedule"].accrued)
        money = lambda v: None if v is None else round(float(v), 2)
        observed = b.get("market_price")
        observed = float(observed) if observed is not None and pd.notna(observed) else None
        supplied = b.get("yield_to_maturity")
        return {
            "bond_id": b["bond_id"], "issuer": b["issuer"], "rating": b["rating"], "sector": f["sector"],
            "valuation_date": as_of.isoformat(), "currency": SUPPORTED_CURRENCY, "face_value": face,
            "estimated_fair_value": money(value), "lower_bound": money(lower), "upper_bound": money(upper),
            "confidence_level": level, "interval_type": "split-conformal prediction interval (clean price)",
            "calibration_group": group, "calibration_n": n_cal,
            "valuation_method": "Hybrid Valuation", "reliability_status": status,
            "reliability_reasons": [r for _, r in issues], "is_estimate": True,
            "dirty_price": money(dirty), "accrued_interest": money(accrued),
            "estimated_yield": ytm, "benchmark_rate": f["rf_rate"] + rate_shift, "estimated_spread_bps": mu * 1e4,
            "modified_duration": risk.modified_duration, "macaulay_duration": risk.macaulay_duration,
            "convexity": risk.convexity, "dv01": risk.dv01, "remaining_years": f["ttm"],
            "methods": {
                "deterministic_baseline": {"value": money(self.price(p, base_spread, rate_shift)), "spread_bps": base_spread * 1e4,
                                           "description": "benchmark + median training spread for the rating (DCF)"},
                "comparables": {"value": money(comp_value),
                                "spread_bps": f["comp_spread"] * 1e4 if comp_value is not None else None,
                                "close_count": f["comp_count"], "description": "median spread of nearest recent comparables (DCF)"},
                "ml_hybrid": {"value": money(value), "spread_bps": mu * 1e4},
                "supplied_yield": {"value": money(clean_price(p["schedule"], supplied, freq)), "yield": supplied}
                if supplied is not None else None,
            },
            "observed_market_price": observed,
            "indicators_as_of": b.get("indicators_as_of", as_of.isoformat()),
            "last_observed_price": b.get("last_observed_price"), "last_observed_date": b.get("last_observed_date"),
            "observed_yield": _safe_yield(p, observed, freq),
            "liquidity": liq, "out_of_distribution": ood,
            "disclaimer": "Model estimate, not a traded or executable price.",
        }

    def value_many(self, bonds: list[dict], level: float = 0.90) -> list[dict]:
        """One result per input; invalid inputs yield {'bond_id', 'error'}."""
        prepared: list[tuple[int, dict]] = []
        out: list[dict] = [{} for _ in bonds]
        for i, bond in enumerate(bonds):
            try:
                prepared.append((i, self.prepare(bond)))
            except ValueError as exc:
                out[i] = {"bond_id": bond.get("bond_id"), "error": str(exc)}
        if prepared:
            mu, sigma = self.bundle.predict([p["features"] for _, p in prepared])
            for (i, p), m, s in zip(prepared, mu, sigma):
                try:
                    out[i] = self.assemble(p, float(m), float(s), level)
                except ValueError as exc:
                    out[i] = {"bond_id": p["bond"]["bond_id"], "error": str(exc)}
        return out

    def value(self, bond: dict, level: float = 0.90) -> dict:
        p = self.prepare(bond)
        mu, sigma = self.bundle.predict([p["features"]])
        return self.assemble(p, float(mu[0]), float(sigma[0]), level)

    def comparables_table(self, bond: dict) -> list[dict]:
        p = self.prepare(bond)
        t = self.pool.frame.iloc[p["comp_index"]]
        return [{"bond_id": r.bond_id, "issuer": r.issuer, "rating": r.rating, "sector": r.sector,
                 "observation_date": r.observation_date.date().isoformat(),
                 "remaining_years": round(r.ttm, 2), "spread_bps": round(r.spread * 1e4, 1)} for r in t.itertuples()]


def _safe_yield(p: dict, price: float | None, freq: int) -> float | None:
    if price is None:
        return None
    try:
        return yield_from_clean(p["schedule"], price, freq)
    except ValueError:
        return None
