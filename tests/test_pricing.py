"""Reference values: Microsoft's published PRICE/YIELD/DURATION/MDURATION examples
and closed-form hand calculations."""
from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings, strategies as st

from src.valuation.bond_pricing import (clean_price, dirty_price, price_decimal, risk_measures,
                                        yield_from_clean)
from src.valuation.cashflows import add_months, build_schedule, days_30_360


def sched(c, f, issue, mat, settle, dc="30/360", face=100):
    return build_schedule(face, c, f, issue, mat, settle, dc)


def test_excel_price_example():
    s = sched(0.0575, 2, date(2007, 11, 15), date(2017, 11, 15), date(2008, 2, 15))
    assert clean_price(s, 0.065, 2) == pytest.approx(94.63436162, abs=1e-7)


def test_excel_yield_example():
    s = sched(0.0575, 2, date(2006, 11, 15), date(2016, 11, 15), date(2008, 2, 15))
    assert yield_from_clean(s, 95.04287, 2) == pytest.approx(0.065, abs=1e-6)


def test_excel_duration_example():
    s = sched(0.08, 2, date(2018, 1, 1), date(2048, 1, 1), date(2018, 7, 1), "ACT/ACT")
    assert risk_measures(s, 0.09, 2).macaulay_duration == pytest.approx(10.9191453, abs=1e-6)


def test_excel_mduration_example():
    s = sched(0.08, 2, date(2008, 1, 1), date(2016, 1, 1), date(2008, 1, 1), "ACT/ACT")
    assert risk_measures(s, 0.09, 2).modified_duration == pytest.approx(5.73567, abs=1e-5)


def test_par_bond_on_coupon_date():
    s = sched(0.08, 2, date(2020, 1, 15), date(2030, 1, 15), date(2025, 1, 15))
    assert clean_price(s, 0.08, 2) == pytest.approx(100, abs=1e-10)
    assert s.accrued == 0 and len(s.flows) == 10


def test_zero_coupon_closed_form():
    s = sched(0.0, 1, date(2025, 1, 1), date(2030, 1, 1), date(2025, 1, 1), face=1000)
    assert dirty_price(s, 0.07, 1) == pytest.approx(1000 / 1.07**5, rel=1e-12)


def test_accrued_interest_by_day_count():
    args = (0.12, 2, date(2024, 1, 1), date(2029, 1, 1), date(2025, 4, 1))
    assert float(sched(*args, "30/360", 1000).accrued) == pytest.approx(30.0)
    assert float(sched(*args, "ACT/ACT", 1000).accrued) == pytest.approx(60 * 90 / 181)
    assert float(sched(*args, "ACT/365F", 1000).accrued) == pytest.approx(1000 * 0.12 * 90 / 365)


def test_short_first_stub_coupon_prorated():
    s = sched(0.10, 2, date(2025, 4, 1), date(2027, 1, 1), date(2025, 4, 1), "30/360", 1000)
    assert float(s.flows[0].coupon) == pytest.approx(25.0)
    assert s.accrued == 0


def test_schedule_frequency_and_end_of_month():
    for f in (1, 2, 4, 12):
        s = sched(0.08, f, date(2024, 2, 29), date(2027, 2, 28), date(2024, 2, 29))
        assert len(s.flows) == 3 * f
        assert sum(x.principal for x in s.flows) == 100
    s = sched(0.08, 2, date(2024, 8, 31), date(2026, 8, 31), date(2024, 8, 31))
    assert [x.pay_date for x in s.flows][:2] == [date(2025, 2, 28), date(2025, 8, 31)]
    assert add_months(date(2025, 1, 31), 1, False) == date(2025, 2, 28)
    assert days_30_360(date(2025, 1, 31), date(2025, 3, 31)) == 60


@pytest.mark.parametrize("kw", [dict(mat=date(2020, 1, 1)), dict(c=-0.01), dict(f=3),
                                dict(settle=date(2031, 1, 1)), dict(settle=date(2019, 1, 1)),
                                dict(dc="BUS/252"), dict(face=0)])
def test_invalid_terms_rejected(kw):
    a = dict(c=0.08, f=2, issue=date(2020, 1, 1), mat=date(2030, 1, 1), settle=date(2025, 1, 1), dc="30/360", face=100)
    a.update(kw)
    with pytest.raises(ValueError):
        sched(**a)


@pytest.mark.parametrize("y", [-1.0, 25.0, float("nan"), float("inf")])
def test_unsupported_yields_rejected(y):
    s = sched(0.08, 2, date(2020, 1, 1), date(2030, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError):
        dirty_price(s, y, 2)


bonds = st.tuples(st.floats(0, 0.25), st.sampled_from([1, 2, 4, 12]), st.integers(1, 30),
                  st.integers(0, 360), st.sampled_from(["30/360", "ACT/ACT", "ACT/365F"]))


@settings(max_examples=120, deadline=None)
@given(bonds, st.floats(-0.02, 2.0), st.floats(0.0001, 0.2))
def test_price_positive_and_decreasing_in_yield(b, y, bump):
    c, f, years, offset, dc = b
    issue = date(2025, 1, 15)
    settle = date.fromordinal(issue.toordinal() + min(offset, 330))
    s = sched(c, f, issue, add_months(issue, 12 * years, False), settle, dc, 1000)
    p0, p1 = dirty_price(s, y, f), dirty_price(s, y + bump, f)
    assert p0 > 0 and p1 > 0 and p1 < p0


@settings(max_examples=80, deadline=None)
@given(bonds, st.floats(0.0, 0.5))
def test_yield_roundtrip_and_decimal_agreement(b, y):
    c, f, years, offset, dc = b
    issue = date(2025, 1, 15)
    settle = date.fromordinal(issue.toordinal() + min(offset, 330))
    s = sched(c, f, issue, add_months(issue, 12 * min(years, 10), False), settle, dc)
    clean = clean_price(s, y, f)
    if clean > 0.01:
        assert yield_from_clean(s, clean, f) == pytest.approx(y, abs=1e-6)
    dec_clean, _ = price_decimal(s, y, f)
    assert isinstance(dec_clean, Decimal) and float(dec_clean) == pytest.approx(clean, abs=1e-4)
