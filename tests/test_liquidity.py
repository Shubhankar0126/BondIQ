import numpy as np
from hypothesis import given, settings, strategies as st

from src.liquidity.scoring import liquidity_score
from src.liquidity.stress_testing import stress_features
from src.monitoring.drift import classify, drift_report, psi
from src.scenarios.simulator import stress

BASE = {"trades_90d": 20.0, "bid_ask_bps": 40.0, "days_since_last_trade": 10.0,
        "log_volume_90d": 3.0, "comp_count": 10, "log_issue_size": 5.5}


@settings(max_examples=150)
@given(st.floats(0, 500), st.floats(0, 2000), st.floats(0, 1000), st.floats(0, 0.95))
def test_score_bounded_and_falls_under_stress(trades, ba, days, s):
    f = {**BASE, "trades_90d": trades, "bid_ask_bps": ba, "days_since_last_trade": days}
    a, b = liquidity_score(f, 100), liquidity_score(stress_features(f, s), 100)
    assert 0 <= b["score"] <= a["score"] + 0.1 <= 100.1


def test_missing_is_not_zero():
    f = {**BASE, "trades_90d": np.nan, "bid_ask_bps": np.nan, "days_since_last_trade": np.nan, "log_volume_90d": np.nan}
    r = liquidity_score(f, 100)
    assert r["basis"] == "proxy-based estimate" and r["score"] > 0
    assert "bid_ask_spread" not in r["components"]
    assert np.isnan(stress_features(f, 0.5)["bid_ask_bps"])


def test_stress_never_raises_value(engine, bond):
    r = stress(engine, bond)
    values = [r["base"]["estimated_fair_value"]] + [x["stressed_value"] for x in r["stresses"]]
    assert all(b <= a + 0.01 for a, b in zip(values, values[1:]))
    for x in r["stresses"]:
        assert x["lower_bound"] <= x["stressed_value"] <= x["upper_bound"]
        assert x["liquidity_score_change"] <= 0
    extreme = stress(engine, {**bond, "bid_ask_bps": 250.0}, [0.9])["stresses"][0]
    assert extreme["extrapolation_risk"]


def test_psi_and_drift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.1
    assert classify(psi(a, rng.normal(1.0, 1, 2000))) == "Significant drift"
    import pandas as pd
    assert drift_report(pd.DataFrame({"x": a}), pd.DataFrame({"x": a[:5]}), ["x"])["status"] == "Insufficient data"
