import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.preprocessing.feature_engineering import FEATURES
from src.uncertainty.conformal import conformal_quantile


def test_finite_sample_rank():
    s = np.arange(1, 20)                       # n=19
    assert conformal_quantile(s, 0.90) == 18   # ceil(20*0.9)=18
    assert conformal_quantile(s, 0.95) == 19
    assert conformal_quantile(s[:10], 0.95) == float("inf")   # too few points
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.9)


@settings(max_examples=100)
@given(st.lists(st.floats(0, 1e3), min_size=30, max_size=200))
def test_quantile_monotone_in_level(scores):
    assert conformal_quantile(scores, 0.8) <= conformal_quantile(scores, 0.9) <= conformal_quantile(scores, 0.95)


def test_coverage_under_exchangeability():
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(400):
        x = np.abs(rng.standard_t(3, 600))
        cov.append(np.mean(x[200:] <= conformal_quantile(x[:200], 0.9)))
    assert 0.89 <= np.mean(cov) <= 0.915


def test_no_issuer_leakage(workspace, engine):
    from src.models.training import split_issuers
    g = split_issuers(workspace["obs"].issuer, 7)
    assert not (g["train"] & g["test_unseen"]) and not (g["train"] & g["cal_unseen"])
    assert set(engine.bundle.pool.issuer) <= g["train"]
    d = workspace["metrics"]["meta"]["split_dates"]
    assert d["fit"][1] < d["val"][0] and d["val"][1] < d["cal_seen"][0] and d["cal_seen"][1] < d["test_seen"][0]
    assert len(engine.bundle.reference) == workspace["metrics"]["meta"]["split_rows"]["fit"]
    assert list(engine.bundle.reference.columns) == FEATURES


def test_intervals_nest_and_contain_estimate(engine, bond):
    widths = []
    for level in (0.8, 0.9, 0.95):
        v = engine.value(bond, level)
        assert v["lower_bound"] <= v["estimated_fair_value"] <= v["upper_bound"]
        widths.append(v["upper_bound"] - v["lower_bound"])
    assert widths == sorted(widths)


def test_insufficient_calibration_warns(engine, bond):
    from src.models.prediction import ModelBundle
    from src.valuation.valuation_engine import ValuationEngine
    small = dict(engine.bundle.d)
    small["scores"] = {k: v[:8] for k, v in small["scores"].items()}
    v = ValuationEngine(ModelBundle(small)).value(bond, 0.95)
    assert v["lower_bound"] is None and v["reliability_status"] == "Unreliable"
    assert any("insufficient calibration" in r for r in v["reliability_reasons"])
