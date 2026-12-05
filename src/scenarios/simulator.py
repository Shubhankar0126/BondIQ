"""What-if analysis and liquidity stress built on the valuation engine.

Assumptions: a parallel rate shock moves the benchmark yield and leaves the model
spread unchanged (spread-rate interaction is not identified from this data).
Coupon, rating, maturity and liquidity changes rebuild cash flows/features and
re-run the model. A scenario maturity moves the maturity date, keeping issue date.
Risk class: High if rating below BBB- or liquidity Very Low or modified duration > 7;
Low if rating AA- or better and liquidity High/Moderate and duration <= 4; else Medium.
Intervals are conditional on the scenario inputs; rate uncertainty is not included.
"""
from __future__ import annotations

from datetime import timedelta

from ..liquidity.stress_testing import DEFAULT_LEVELS, stress_features
from ..preprocessing.validation import rating_notch
from ..valuation.valuation_engine import ValuationEngine


def risk_class(v: dict) -> str:
    notch, liq, dur = rating_notch(v["rating"]), v["liquidity"]["class"], v["modified_duration"]
    if notch > rating_notch("BBB-") or liq == "Very Low" or dur > 7:
        return "High"
    if notch <= rating_notch("AA-") and liq in ("High", "Moderate") and dur <= 4:
        return "Low"
    return "Medium"


def simulate(engine: ValuationEngine, bond: dict, changes: dict, level: float = 0.90) -> dict:
    base_p = engine.prepare(bond)
    mu0, s0 = engine.bundle.predict([base_p["features"]])
    base = engine.assemble(base_p, float(mu0[0]), float(s0[0]), level)

    new = dict(base_p["bond"])
    if changes.get("coupon_rate") is not None:
        new["coupon_rate"] = changes["coupon_rate"]
    if changes.get("rating"):
        new["rating"] = changes["rating"]
    years = changes.get("remaining_years")
    if years is not None:
        if not 0.1 <= years <= 40:
            raise ValueError("remaining_years must be between 0.1 and 40")
        new["maturity_date"] = (new["observation_date"] + timedelta(days=round(years * 365.25))).date().isoformat()
    p = engine.prepare(new)
    severity = changes.get("liquidity_stress") or 0.0
    unstressed = dict(p["features"])
    p["features"] = stress_features(unstressed, severity)
    mu, s = engine.bundle.predict([p["features"], unstressed])
    spread, sigma = float(mu[0]), float(s[0])
    if severity:
        spread, sigma = max(spread, float(mu[1])), max(sigma, float(s[1]))
    shift = (changes.get("rate_shift_bps") or 0.0) / 1e4
    scen = engine.assemble(p, spread, sigma, level, shift)
    for v in (base, scen):
        v["risk_class"] = risk_class(v)
        v["interval_width"] = None if v["lower_bound"] is None else round(v["upper_bound"] - v["lower_bound"], 2)
    return {"base": base, "scenario": scen,
            "delta": {"value": round(scen["estimated_fair_value"] - base["estimated_fair_value"], 2),
                      "yield_bps": (scen["estimated_yield"] - base["estimated_yield"]) * 1e4,
                      "modified_duration": scen["modified_duration"] - base["modified_duration"],
                      "rate_effect_on_base_bond": round(engine.price(base_p, float(mu0[0]), shift)
                                                        - engine.price(base_p, float(mu0[0])), 2)}}


def stress(engine: ValuationEngine, bond: dict, severities=DEFAULT_LEVELS, level: float = 0.90) -> dict:
    p = engine.prepare(bond)
    feats = [p["features"]] + [stress_features(p["features"], s) for s in severities]
    mu, sigma = engine.bundle.predict(feats)
    base = engine.assemble(p, float(mu[0]), float(sigma[0]), level)
    rows = []
    ba0 = p["features"]["bid_ask_bps"]
    for sev, f, m, s in zip(severities, feats[1:], mu[1:], sigma[1:]):
        q = {**p, "features": f}
        v = engine.assemble(q, max(float(m), float(mu[0])), max(float(s), float(sigma[0])), level)
        exit_cost = (base["estimated_fair_value"] * 0.5 * (f["bid_ask_bps"] - ba0) / 1e4
                     if ba0 == ba0 else None)
        rows.append({"severity": sev, "stressed_value": v["estimated_fair_value"],
                     "change": round(v["estimated_fair_value"] - base["estimated_fair_value"], 2),
                     "change_pct": (v["estimated_fair_value"] / base["estimated_fair_value"] - 1) * 100,
                     "spread_bps": v["estimated_spread_bps"], "lower_bound": v["lower_bound"],
                     "upper_bound": v["upper_bound"], "liquidity_score": v["liquidity"]["score"],
                     "liquidity_class": v["liquidity"]["class"],
                     "liquidity_score_change": round(v["liquidity"]["score"] - base["liquidity"]["score"], 1),
                     "extra_exit_cost": None if exit_cost is None else round(exit_cost, 2),
                     "extrapolation_risk": bool(v["out_of_distribution"]),
                     "extrapolation_details": v["out_of_distribution"]})
    notes = ["Interval coverage is not validated for hypothetical stressed states."]
    if base["liquidity"]["direct_indicators"] == 0:
        notes.append("No observed liquidity indicators: stress cannot change the model inputs.")
    return {"base": base, "stresses": rows, "notes": notes}
