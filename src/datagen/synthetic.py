"""SYNTHETIC bond market generator. Nothing produced here is a real market observation.

Assumptions
-----------
* INR-like benchmark curve: Nelson-Siegel with level/slope following mean-reverting walks.
* Yield spread = rating curve (convex in notch) + sector premium + issuer effect
  + rating x term interaction + liquidity premium (convex in latent illiquidity)
  + market-wide AR(1) factor scaled by credit quality + persistent bond effect
  + Student-t(5) noise whose scale rises with illiquidity (heteroscedastic, fat-tailed).
* Observed price = DCF price at that yield. A bond is observed in a month with a
  probability that rises with its latent liquidity.
* Latent liquidity, issuer and bond effects are NOT in the output, so no model can
  recover the generating formula exactly.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..valuation.bond_pricing import clean_price
from ..valuation.cashflows import add_months, build_schedule

TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
SECTOR_PREMIUM = {"PSU": -0.0025, "Banking": -0.0008, "Power": 0.0006, "Manufacturing": 0.0008,
                  "Telecom": 0.0015, "Infrastructure": 0.0018, "NBFC": 0.0025, "RealEstate": 0.0055}
RATING_SET = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB"]


def month_ends(start: date, n: int) -> list[date]:
    first = add_months(date(start.year, start.month, 1), 1, False)
    return [date.fromordinal(add_months(first, i, False).toordinal() - 1) for i in range(n)]


def generate(seed: int = 42, n_issuers: int = 220, n_bonds: int = 1400, n_months: int = 36
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = month_ends(date(2023, 12, 1), n_months)      # Dec-2023 .. Nov-2026
    level, slope, market = 0.0720, -0.0060, 0.0
    curves, factors = [], []
    for _ in dates:
        level += 0.15 * (0.0715 - level) + rng.normal(0, 0.0012)
        slope += 0.15 * (-0.0065 - slope) + rng.normal(0, 0.0007)
        market = 0.75 * market + rng.normal(0, 0.0008)
        t = np.array(TENORS)
        load = (1 - np.exp(-t / 2.5)) / (t / 2.5)
        curves.append(level + slope * load)
        factors.append(market)

    sectors = rng.choice(list(SECTOR_PREMIUM), n_issuers)
    quality = np.clip(rng.gamma(2.2, 1.7, n_issuers).astype(int), 0, len(RATING_SET) - 1)
    issuer_effect = rng.normal(0, 0.0022, n_issuers)
    rows = []
    for b in range(n_bonds):
        i = b % n_issuers if b < n_issuers else int(rng.integers(n_issuers))
        notch = int(quality[i]) + 1
        freq = int(rng.choice([1, 2, 4, 12], p=[0.5, 0.35, 0.1, 0.05]))
        tenor = int(rng.choice([3, 5, 7, 10, 15], p=[0.25, 0.3, 0.2, 0.18, 0.07]))
        issue = date(int(rng.integers(2017, 2025)), int(rng.integers(1, 13)), int(rng.integers(1, 29)))
        maturity = add_months(issue, 12 * tenor, False)
        size = float(np.round(rng.lognormal(5.5, 0.9), 1))
        face = float(rng.choice([1000, 10000, 100000], p=[0.6, 0.3, 0.1]))
        latent = float(np.clip(rng.beta(2, 2.2) + 0.12 * (np.log(size) - 5.5) - 0.025 * (notch - 5), 0.02, 0.98))
        base = lambda n: 0.0045 + 0.00105 * n + 0.000115 * n**2
        coupon = float(np.round((0.069 + base(notch) + SECTOR_PREMIUM[sectors[i]] + rng.normal(0, 0.006)) * 400) / 400)
        if rng.random() < 0.04:
            coupon = 0.0
        dc = str(rng.choice(["30/360", "ACT/ACT", "ACT/365F"], p=[0.3, 0.5, 0.2]))
        bond_effect = rng.normal(0, 0.0008)
        for m, d in enumerate(dates):
            if not (issue <= d < maturity) or (maturity - d).days < 90:
                continue
            if rng.random() > 0.12 + 0.75 * latent:
                continue
            liq = float(np.clip(latent + rng.normal(0, 0.06), 0.01, 0.99))
            ttm = (maturity - d).days / 365.25
            illiq = 1 - liq
            spread = (base(notch) + SECTOR_PREMIUM[sectors[i]] + issuer_effect[i]
                      + 0.00022 * notch * np.log1p(ttm) + 0.0110 * illiq**2.2
                      + factors[m] * (0.5 + notch / 8) + bond_effect)
            spread += rng.standard_t(5) * (0.0006 + 0.0033 * illiq**2) * (1 + notch / 14)
            spread = max(spread, 0.0005)
            rf = float(np.interp(ttm, TENORS, curves[m]))
            price = clean_price(build_schedule(face, coupon, freq, issue, maturity, d, dc), rf + spread, freq)
            # activity in the 90 days BEFORE this observation, which may be none at all
            trades = float(rng.poisson(70 * liq**3))
            recency = float(int(rng.exponential(1 + 45 * illiq**2)))
            if trades == 0:
                recency = float(90 + int(rng.exponential(30 + 150 * illiq**2)))
            else:
                recency = min(recency, 89.0)
            rows.append({
                "bond_id": f"BOND_{b + 1:05d}", "issuer": f"SynthIssuer {i + 1:03d}",
                "face_value": face, "coupon_rate": coupon, "coupon_frequency": freq, "day_count": dc,
                "issue_date": issue.isoformat(), "maturity_date": maturity.isoformat(),
                "rating": RATING_SET[notch - 1], "sector": sectors[i], "currency": "INR",
                "observation_date": d.isoformat(), "market_price": round(price, 4),
                "trades_90d": trades,
                "bid_ask_bps": np.nan if rng.random() < 0.07 else round(float((8 + 260 * illiq**2) * rng.lognormal(0, 0.25)), 1),
                "days_since_last_trade": recency,
                "volume_90d": np.nan if rng.random() < 0.06 else round(float(trades * size * 0.004 * rng.lognormal(0, 0.4)), 2),
                "issue_size": size, "data_source": "SYNTHETIC",
            })
    curve_df = pd.DataFrame(curves, columns=[f"t{t}" for t in TENORS]).round(6)
    curve_df.insert(0, "date", [d.isoformat() for d in dates])
    return pd.DataFrame(rows), curve_df
