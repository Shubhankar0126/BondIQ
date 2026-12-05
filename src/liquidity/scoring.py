"""Liquidity score 0-100 (higher = more liquid).

component            transform                                  weight
trading frequency    100*min(1, ln(1+trades_90d)/ln(61))         0.25
bid-ask spread       100*exp(-max(bps-5,0)/100)                  0.30
recency              100*exp(-days_since_last_trade/30)          0.20
volume               100*min(1, ln(1+vol)/ln(1+train p95))       0.15
comparable activity  100*min(1, close_comparables/15)  (proxy)   0.10
Missing components are dropped and weights renormalised; they are never set to zero.
With no direct observation an issue-size proxy is added and the basis says so.
The weights are expert-judgement design choices, not statistically estimated.
Classes: >=70 High, >=45 Moderate, >=25 Low, otherwise Very Low.
"""
from __future__ import annotations

import numpy as np

WEIGHTS = {"trading_frequency": 0.25, "bid_ask_spread": 0.30, "recency": 0.20,
           "volume": 0.15, "comparable_activity": 0.10}


def classify(score: float) -> str:
    return "High" if score >= 70 else "Moderate" if score >= 45 else "Low" if score >= 25 else "Very Low"


def liquidity_score(f: dict, volume_ref: float) -> dict:
    ok = lambda k: f.get(k) is not None and np.isfinite(f[k])
    parts: dict[str, float] = {}
    if ok("trades_90d"):
        parts["trading_frequency"] = 100 * min(1.0, np.log1p(f["trades_90d"]) / np.log(61))
    if ok("bid_ask_bps"):
        parts["bid_ask_spread"] = 100 * float(np.exp(-max(f["bid_ask_bps"] - 5, 0) / 100))
    if ok("days_since_last_trade"):
        parts["recency"] = 100 * float(np.exp(-f["days_since_last_trade"] / 30))
    if ok("log_volume_90d"):
        parts["volume"] = 100 * min(1.0, f["log_volume_90d"] / np.log1p(volume_ref))
    direct = len(parts)
    parts["comparable_activity"] = 100 * min(1.0, f.get("comp_count", 0) / 15)
    weights = {k: WEIGHTS[k] for k in parts}
    if direct == 0 and ok("log_issue_size"):
        parts["issue_size_proxy"] = float(np.clip((f["log_issue_size"] - 3) / 5, 0, 1) * 100)
        weights["issue_size_proxy"] = 0.20
    score = float(sum(parts[k] * weights[k] for k in parts) / sum(weights.values()))
    basis = "observed" if direct == 4 else "partly proxy-based" if direct else "proxy-based estimate"
    return {"score": round(score, 1), "class": classify(score), "basis": basis,
            "direct_indicators": direct, "components": {k: round(float(v), 1) for k, v in parts.items()}}
