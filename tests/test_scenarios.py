import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.scenarios.simulator import simulate


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(shift=st.integers(1, 600))
def test_higher_rates_lower_price(engine, bond, shift):
    r = simulate(engine, bond, {"rate_shift_bps": shift})
    assert r["delta"]["value"] < 0 and r["delta"]["yield_bps"] == pytest.approx(shift, abs=1e-6)
    assert r["delta"]["modified_duration"] < 0


def test_no_change_is_identity(engine, bond):
    assert simulate(engine, bond, {})["delta"]["value"] == 0


def test_coupon_rating_maturity(engine, bond):
    assert simulate(engine, bond, {"coupon_rate": 0.10})["delta"]["value"] > 0
    down = simulate(engine, bond, {"rating": "BB"})
    assert down["scenario"]["risk_class"] == "High" and down["delta"]["yield_bps"] > 0
    short = simulate(engine, bond, {"remaining_years": 1.0})
    assert short["scenario"]["modified_duration"] < short["base"]["modified_duration"]
    with pytest.raises(ValueError):
        simulate(engine, bond, {"remaining_years": 99})
