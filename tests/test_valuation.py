from concurrent.futures import ThreadPoolExecutor

import pytest


def test_valuation_contract(engine, bond):
    v = engine.value(bond)
    assert v["estimated_fair_value"] > 0 and v["is_estimate"]
    assert v["dirty_price"] == pytest.approx(v["estimated_fair_value"] + v["accrued_interest"], abs=0.02)
    assert v["calibration_group"] == ("seen" if bond["issuer"] in engine.bundle.train_issuers else "unseen")


def test_observed_price_is_not_an_input(engine, bond):
    a = engine.value(bond)
    b = engine.value({**bond, "market_price": 5000.0})
    assert a["estimated_fair_value"] == b["estimated_fair_value"] and b["observed_market_price"] == 5000.0


@pytest.mark.parametrize("change", [{"face_value": None}, {"rating": "XYZ"}, {"rating": "D"},
                                    {"currency": "USD"}, {"maturity_date": "2026-01-01"},
                                    {"coupon_rate": float("nan")}])
def test_unvaluable_inputs(engine, bond, change):
    with pytest.raises(ValueError):
        engine.value({**bond, **change})


def test_out_of_distribution_flagged(engine, bond):
    v = engine.value({**bond, "coupon_rate": 0.45, "bid_ask_bps": 9000.0})
    assert v["out_of_distribution"] and v["reliability_status"] in ("Low", "Unreliable")


def test_batch_matches_single_and_isolates_errors(engine, bond):
    out = engine.value_many([bond, {**bond, "rating": "??"}])
    assert out[0]["estimated_fair_value"] == engine.value(bond)["estimated_fair_value"]
    assert "error" in out[1]


def test_concurrent_requests_are_consistent(engine, services, bond):
    bonds = [{**bond, "bond_id": f"C{i}", "coupon_rate": 0.06 + i * 0.002} for i in range(12)]
    expected = [engine.value(b)["estimated_fair_value"] for b in bonds]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda b: engine.value(b)["estimated_fair_value"], bonds * 3))
        explained = list(ex.map(lambda b: services.explainer.explain(b)["model_price"], bonds[:6]))
    assert got == expected * 3
    assert explained == pytest.approx(expected[:6], abs=0.01)


def test_shap_additivity(services, bond):
    e = services.explainer.explain(bond)
    assert e["additivity_error_bps"] < 1e-6
    total = sum(r["price_effect"] for r in e["contributions"])
    assert e["price_at_base_spread"] + total == pytest.approx(e["model_price"], abs=1e-6)


def test_stored_bond_is_rolled_forward(bond):
    from datetime import date

    from src.api.services import roll_forward
    old = {**bond, "observation_date": "2026-05-31", "market_price": 9900.0}
    new = roll_forward(old, date(2026, 11, 30))
    assert new["observation_date"] == "2026-11-30" and new["market_price"] is None
    assert new["days_since_last_trade"] == 15 + 183 and new["trades_90d"] == 0
    assert new["last_observed_price"] == 9900.0 and old["trades_90d"] == 12.0
