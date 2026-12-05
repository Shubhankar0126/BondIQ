"""Discounted cash flow pricing, yield solving and risk measures.

dirty = sum CF_k / (1 + y/m) ** n_k, where n_k is the time to flow k in coupon periods.
When only one coupon period remains the same compounded formula is used (not the
money-market simple-interest convention). clean = dirty - accrued.
Float64 is used for iteration, bulk work, interval bounds and risk measures; the
reported fair value and dirty price use `price_decimal`. The two are tested together.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

import numpy as np
from scipy.optimize import brentq

from .cashflows import Schedule

YIELD_FLOOR, YIELD_CAP = -0.50, 20.0


def check_yield(y: float, freq: int) -> None:
    if not np.isfinite(y) or y < YIELD_FLOOR or y > YIELD_CAP:
        raise ValueError(f"yield {y} outside supported range [{YIELD_FLOOR}, {YIELD_CAP}]")
    if 1 + y / freq <= 0:
        raise ValueError("yield implies a non-positive discount factor")


def _arrays(s: Schedule) -> tuple[np.ndarray, np.ndarray]:
    return np.array([float(f.amount) for f in s.flows]), np.array(s.periods)


def _dirty(cf: np.ndarray, n: np.ndarray, y: float, freq: int) -> float:
    return float(np.sum(cf * np.exp(-n * np.log1p(y / freq))))


def dirty_price(s: Schedule, y: float, freq: int) -> float:
    check_yield(y, freq)
    return _dirty(*_arrays(s), y, freq)


def clean_price(s: Schedule, y: float, freq: int) -> float:
    return dirty_price(s, y, freq) - float(s.accrued)


def price_decimal(s: Schedule, y: float, freq: int) -> tuple[Decimal, Decimal]:
    """(clean, dirty) rounded half-even to 4 decimal places using Decimal arithmetic."""
    check_yield(y, freq)
    with localcontext() as ctx:
        ctx.prec = 34
        base = 1 + Decimal(str(y)) / Decimal(freq)
        dirty = sum((f.amount / base ** Decimal(str(n)) for f, n in zip(s.flows, s.periods)), Decimal(0))
        q = Decimal("0.0001")
        return ((dirty - s.accrued).quantize(q, ROUND_HALF_EVEN), dirty.quantize(q, ROUND_HALF_EVEN))


def yield_from_clean(s: Schedule, clean: float, freq: int) -> float:
    if not np.isfinite(clean) or clean <= 0:
        raise ValueError("price must be a positive finite number")
    cf, n = _arrays(s)
    target = clean + float(s.accrued)
    f = lambda y: _dirty(cf, n, y, freq) - target
    with np.errstate(over="ignore"):
        lo, hi = f(YIELD_FLOOR), f(YIELD_CAP)
        if lo < 0 or hi > 0:
            raise ValueError("price implies a yield outside the supported range")
        return float(brentq(f, YIELD_FLOOR, YIELD_CAP, xtol=1e-12, maxiter=200))


@dataclass(frozen=True)
class RiskMeasures:
    macaulay_duration: float   # years
    modified_duration: float
    convexity: float           # years^2
    dv01: float                # currency value of 1bp


def risk_measures(s: Schedule, y: float, freq: int) -> RiskMeasures:
    check_yield(y, freq)
    cf, n = _arrays(s)
    pv = cf * np.exp(-n * np.log1p(y / freq))
    p = pv.sum()
    mac = float(np.sum(pv * n / freq) / p)
    mod = mac / (1 + y / freq)
    cvx = float(np.sum(pv * n * (n + 1)) / (p * freq**2 * (1 + y / freq) ** 2))
    return RiskMeasures(mac, mod, cvx, float(mod * p * 1e-4))
