"""Shared dashboard helpers. The UI talks to the backend over HTTP only."""
from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API = os.getenv("BONDIQ_API_URL", "http://localhost:8000").rstrip("/") + "/api/v1"
ACCENT, GOOD, WARN, BAD = "#4da3ff", "#35c79a", "#e5b454", "#e5686b"

CSS = """<style>
[data-testid="stMetric"]{background:#121b2d;border:1px solid #223152;border-radius:8px;padding:12px 14px}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:1.5rem}
h1{font-size:1.7rem!important;letter-spacing:-.01em} h3{font-size:1.1rem!important}
.badge{display:inline-block;padding:3px 10px;border-radius:4px;font-weight:600;font-size:.85rem;border:1px solid}
</style>"""


@st.cache_resource
def client() -> httpx.Client:
    return httpx.Client(timeout=60)


def call(method: str, path: str, **kw):
    try:
        r = client().request(method, f"{API}/{path}", **kw)
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the BondIQ API at {API}: {exc}")
        st.stop()
    if r.status_code >= 400:
        st.error(f"Request rejected ({r.status_code}): {r.json().get('detail', r.text)}")
        st.stop()
    return r.json()


def header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


def style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10, r=10, t=45, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def show(fig: go.Figure, height: int = 340) -> None:
    st.plotly_chart(style(fig, height), width="stretch", theme=None)


def portfolio() -> pd.DataFrame:
    return pd.DataFrame(call("GET", "portfolio")["bonds"])


def pick_bond(key: str) -> str:
    ids = [b["bond_id"] for b in call("GET", "bonds", params={"limit": 5000})["bonds"]]
    return st.selectbox("Bond (type to search)", ids, key=key)


def money(v) -> str:
    return "n/a" if v is None else f"{v:,.2f}"


def badge(status: str) -> None:
    colour = {"High": GOOD, "Moderate": WARN, "Low": BAD, "Unreliable": BAD}[status]
    st.markdown(f"<span class='badge' style='color:{colour};border-color:{colour}'>Reliability: {status}</span>",
                unsafe_allow_html=True)


def valuation_panel(v: dict) -> None:
    pct = int(round(v["confidence_level"] * 100))
    a, b, c, d = st.columns(4)
    a.metric("Estimated fair value (clean)", money(v["estimated_fair_value"]))
    b.metric(f"{pct}% prediction interval, low", money(v["lower_bound"]))
    c.metric(f"{pct}% prediction interval, high", money(v["upper_bound"]))
    d.metric("Estimated yield", f"{v['estimated_yield']:.3%}")
    e, f, g, h = st.columns(4)
    e.metric("Dirty price", money(v["dirty_price"]))
    f.metric("Accrued interest", money(v["accrued_interest"]))
    g.metric("Modified duration", f"{v['modified_duration']:.2f}")
    h.metric("Liquidity score", f"{v['liquidity']['score']:.0f} / 100",
             f"{v['liquidity']['class']} ({v['liquidity']['basis']})", delta_color="off")
    badge(v["reliability_status"])
    for r in v["reliability_reasons"]:
        st.caption("• " + r)
    st.info(f"Estimate, not a traded price. Valued {v['valuation_date']} (INR, face {v['face_value']:,.0f}); "
            f"liquidity indicators as of {v['indicators_as_of']}; calibration group: {v['calibration_group']} "
            f"issuers, n={v['calibration_n']}.")
    if v.get("last_observed_price") is not None:
        st.caption(f"Last observed price in the dataset: {money(v['last_observed_price'])} on {v['last_observed_date']}.")
