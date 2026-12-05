"""Coupon schedules, day-count conventions and cash flows.

Conventions
-----------
* Coupon dates are generated backwards from maturity in steps of 12/m months.
* End-of-month rule: if maturity is the last day of its month, every coupon date is too.
* A first period that does not start on a schedule date is a short stub: the first
  coupon is pro-rated. Long first coupons are not modelled.
* Dates are unadjusted (no holiday calendar).
* Day counts: "30/360" (US bond basis), "ACT/ACT" (ICMA), "ACT/365F".
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

FREQUENCIES = (1, 2, 4, 12)
DAY_COUNTS = ("30/360", "ACT/ACT", "ACT/365F")


def _is_eom(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    last = calendar.monthrange(y, m + 1)[1]
    return date(y, m + 1, last if eom else min(d.day, last))


def days_30_360(d1: date, d2: date) -> int:
    a, b = min(d1.day, 30), d2.day
    if b == 31 and a == 30:
        b = 30
    return (d2.year - d1.year) * 360 + (d2.month - d1.month) * 30 + (b - a)


def period_fraction(start: date, end: date, ref_start: date, ref_end: date, freq: int, day_count: str) -> float:
    """Fraction of one regular coupon period covered by [start, end]."""
    if day_count == "30/360":
        return days_30_360(start, end) / (360 / freq)
    if day_count == "ACT/ACT":
        return (end - start).days / (ref_end - ref_start).days
    if day_count == "ACT/365F":
        return (end - start).days / (365 / freq)
    raise ValueError(f"unsupported day count: {day_count}")


@dataclass(frozen=True)
class CashFlow:
    pay_date: date
    coupon: Decimal
    principal: Decimal

    @property
    def amount(self) -> Decimal:
        return self.coupon + self.principal


@dataclass(frozen=True)
class Schedule:
    flows: tuple[CashFlow, ...]   # flows strictly after settlement
    periods: tuple[float, ...]    # discounting exponent of each flow, in coupon periods
    accrued: Decimal


def validate_terms(face: float, coupon_rate: float, freq: int, issue: date, maturity: date, day_count: str) -> None:
    if not face > 0:
        raise ValueError("face value must be positive")
    if not 0 <= coupon_rate <= 1:
        raise ValueError("coupon rate must be a decimal between 0 and 1")
    if freq not in FREQUENCIES:
        raise ValueError(f"coupon frequency must be one of {FREQUENCIES}")
    if maturity <= issue:
        raise ValueError("maturity date must be after issue date")
    if day_count not in DAY_COUNTS:
        raise ValueError(f"day count must be one of {DAY_COUNTS}")
    if (maturity - issue).days > 365 * 100:
        raise ValueError("tenor longer than 100 years is not supported")


def build_schedule(face: float, coupon_rate: float, freq: int, issue: date, maturity: date,
                   settlement: date, day_count: str = "30/360") -> Schedule:
    """Remaining cash flows and accrued interest. A coupon paid on settlement belongs to the seller."""
    validate_terms(face, coupon_rate, freq, issue, maturity, day_count)
    if settlement >= maturity:
        raise ValueError("bond has matured: settlement must be before maturity")
    if settlement < issue:
        raise ValueError("settlement date precedes issue date")
    step, eom = 12 // freq, _is_eom(maturity)
    dates = [maturity]
    k = 1
    while dates[-1] > issue:
        dates.append(add_months(maturity, -step * k, eom))
        k += 1
    dates.reverse()                       # dates[0] <= issue < dates[1]
    face_d = Decimal(str(face))
    regular = face_d * Decimal(str(coupon_rate)) / Decimal(freq)
    flows: list[CashFlow] = []
    periods: list[float] = []
    accrued = Decimal(0)
    first_offset = 0.0
    for i in range(1, len(dates)):
        ref_start, end = dates[i - 1], dates[i]
        if end <= settlement:
            continue
        start = max(ref_start, issue)
        coupon = regular
        if start != ref_start:            # short first stub
            coupon = regular * Decimal(str(period_fraction(start, end, ref_start, end, freq, day_count)))
        if not flows:
            elapsed = period_fraction(start, settlement, ref_start, end, freq, day_count)
            accrued = regular * Decimal(str(elapsed))
            # fraction of the current regular period still to run
            since_ref = period_fraction(ref_start, settlement, ref_start, end, freq, day_count)
            first_offset = max(1.0 - since_ref, 0.0)
        flows.append(CashFlow(end, coupon, face_d if end == maturity else Decimal(0)))
        periods.append(first_offset + len(flows) - 1)
    return Schedule(tuple(flows), tuple(periods), accrued)
