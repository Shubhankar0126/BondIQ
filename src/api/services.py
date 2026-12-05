"""Application state: one immutable model, a database and the sample data seed."""
from __future__ import annotations

import json
import logging
from datetime import date

import numpy as np
import pandas as pd

from ..config import settings as s
from ..database.db import Database
from ..explainability.shap_analysis import Explainer
from ..models.prediction import ModelBundle
from ..preprocessing.cleaning import load_and_validate
from ..valuation.valuation_engine import ValuationEngine

log = logging.getLogger(__name__)


def to_records(clean: pd.DataFrame) -> list[dict]:
    keep = ["bond_id", "issuer", "face_value", "coupon_rate", "coupon_frequency", "day_count", "issue_date",
            "maturity_date", "rating", "sector", "currency", "observation_date", "market_price", "trades_90d",
            "bid_ask_bps", "days_since_last_trade", "volume_90d", "issue_size"]
    f = clean[keep].copy()
    for c in ("issue_date", "maturity_date", "observation_date"):
        f[c] = f[c].dt.strftime("%Y-%m-%d")
    f["coupon_frequency"] = f.coupon_frequency.astype(int)
    return f.astype(object).where(f.notna(), None).to_dict("records")


def roll_forward(bond: dict, as_of: date) -> dict:
    """Value a stored bond as of the latest curve date, ageing its last observation.

    Recency grows by the elapsed days; 90-day activity is zero only once the whole window
    has passed with no record. The old price is kept as history, never as today's price.
    """
    last = date.fromisoformat(bond["observation_date"])
    elapsed = (as_of - last).days
    out = {**bond, "indicators_as_of": bond["observation_date"], "last_observed_price": bond.get("market_price"),
           "last_observed_date": bond["observation_date"]}
    if elapsed <= 0 or date.fromisoformat(bond["maturity_date"]) <= as_of:
        return out
    out.update(observation_date=as_of.isoformat(), market_price=None)
    if out.get("days_since_last_trade") is not None:
        out["days_since_last_trade"] += elapsed
    if elapsed >= 90:
        out.update(trades_90d=0.0, volume_90d=0.0)
    return out


class Services:
    def __init__(self, bundle_path=None, database_url: str | None = None, seed_csv=None):
        self.engine = ValuationEngine(ModelBundle.load(bundle_path or s.BUNDLE_PATH))
        self.explainer = Explainer(self.engine)
        self.db = Database(database_url or s.DATABASE_URL)
        self.metrics = json.loads(s.METRICS_PATH.read_text())
        self._portfolio: tuple[int, list[dict]] | None = None
        self.version = 0
        if self.db.count_bonds() == 0:
            result = load_and_validate(seed_csv or s.BONDS_CSV)
            latest = result.clean.sort_values("observation_date").groupby("bond_id").tail(1)
            latest = latest[latest.maturity_date > pd.Timestamp(self.engine.bundle.curves.latest_date())]
            self.db.upsert_bonds(to_records(latest), "sample")
            log.info("seeded %d bonds", len(latest))
            ids = [b["bond_id"] for b in self.db.latest_bonds(limit=100)]
            self.db.log_valuations(self.engine.value_many([self.current_bond(i) for i in ids]))

    def current_bond(self, bond_id: str) -> dict | None:
        bond = self.db.get_bond(bond_id)
        return None if bond is None else roll_forward(bond, self.engine.bundle.curves.latest_date())

    def current_bonds(self, **kw) -> list[dict]:
        latest = self.engine.bundle.curves.latest_date()
        return [roll_forward(b, latest) for b in self.db.latest_bonds(**kw)]

    def portfolio(self) -> list[dict]:
        """Valuations (90%) of the latest record of every stored bond, cached until data changes."""
        version = self.version
        cached = self._portfolio
        if cached and cached[0] == version:
            return cached[1]
        bonds = self.current_bonds(limit=100000)
        rows = []
        for b, v in zip(bonds, self.engine.value_many(bonds)):
            if "error" in v:
                continue
            f = v["face_value"]
            rows.append({"bond_id": v["bond_id"], "issuer": v["issuer"], "rating": v["rating"], "sector": v["sector"],
                         "remaining_years": v["remaining_years"], "value_per_100": v["estimated_fair_value"] / f * 100,
                         "width_per_100": None if v["lower_bound"] is None else (v["upper_bound"] - v["lower_bound"]) / f * 100,
                         "yield": v["estimated_yield"], "spread_bps": v["estimated_spread_bps"],
                         "modified_duration": v["modified_duration"], "liquidity_score": v["liquidity"]["score"],
                         "liquidity_class": v["liquidity"]["class"], "reliability": v["reliability_status"],
                         "valuation_date": v["valuation_date"], "face_value": f, "source": b["source"]})
        self._portfolio = (version, rows)
        return rows

    def drift(self, source: str = "test_window") -> dict:
        from ..monitoring.drift import drift_report
        b = self.engine.bundle
        if source == "test_window":
            current = b.recent
        else:
            bonds = self.current_bonds(limit=100000, source="upload")
            feats = []
            for bond in bonds:
                try:
                    feats.append(self.engine.prepare(bond)["features"])
                except ValueError:
                    continue
            current = pd.DataFrame(feats)
        features = ["ttm", "age", "notch", "coupon_rate", "rf_rate", "curve_slope", "trades_90d",
                    "bid_ask_bps", "days_since_last_trade", "log_volume_90d", "comp_spread"]
        report = drift_report(b.reference, current, features) if len(current) else \
            {"status": "Insufficient data", "n_current": 0, "features": [], "note": "No uploaded bonds yet."}
        report["current_source"] = source
        return report

    @staticmethod
    def clean_json(v):
        if isinstance(v, np.generic):
            return v.item()
        return v
