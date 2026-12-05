from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ACCENT, call, header, pick_bond, show, valuation_panel
from src_ratings import RATINGS, SECTORS

header("Bond Valuation", "Hybrid valuation: model spread over the benchmark curve, discounted cash flows, conformal interval.")
mode = st.radio("Input", ["Stored bond", "Enter bond details"], horizontal=True)
level = st.select_slider("Nominal coverage", [0.80, 0.90, 0.95], value=0.90, format_func=lambda x: f"{x:.0%}")
if mode == "Stored bond":
    ref = {"bond_id": pick_bond("val_bond")}
    run = st.button("Run valuation", type="primary")
else:
    with st.form("manual"):
        a, b, c = st.columns(3)
        bond = {"bond_id": a.text_input("Bond ID", "MANUAL_001"), "issuer": b.text_input("Issuer", "New Issuer Ltd"),
                "face_value": c.number_input("Face value", 1.0, value=10000.0),
                "coupon_rate": a.number_input("Coupon %", 0.0, 100.0, 8.5, 0.05) / 100,
                "coupon_frequency": b.selectbox("Payments per year", [1, 2, 4, 12], index=1),
                "day_count": c.selectbox("Day count", ["30/360", "ACT/ACT", "ACT/365F"]),
                "issue_date": str(a.date_input("Issue date", date(2023, 3, 15), min_value=date(1990, 1, 1))),
                "maturity_date": str(b.date_input("Maturity date", date(2031, 3, 15), max_value=date(2100, 1, 1))),
                "rating": c.selectbox("Credit rating", RATINGS, index=2),
                "sector": a.selectbox("Sector", SECTORS)}
        st.caption("Liquidity indicators: leave blank if not observed (they are not replaced by zero).")
        d, e, f = st.columns(3)
        optional = {"trades_90d": d.number_input("Trades in 90 days", 0.0, value=None),
                    "bid_ask_bps": e.number_input("Bid-ask spread (bps of price)", 0.0, value=None),
                    "days_since_last_trade": f.number_input("Days since last trade", 0.0, value=None),
                    "volume_90d": d.number_input("Volume 90 days (INR crore)", 0.0, value=None),
                    "issue_size": e.number_input("Issue size (INR crore)", 0.01, value=None),
                    "market_price": f.number_input("Observed price, comparison only", 0.01, value=None),
                    "yield_to_maturity": d.number_input("Your yield %, for yield-based price", -50.0, 500.0, value=None)}
        run = st.form_submit_button("Run valuation", type="primary")
    if optional["yield_to_maturity"] is not None:
        optional["yield_to_maturity"] /= 100
    ref = {"bond": {**bond, **{k: v for k, v in optional.items() if v is not None}}}
if run:
    body = {**ref, "confidence_level": level}
    st.session_state["valuation"] = (call("POST", "valuation/predict", json=body), call("POST", "comparables", json=body))
if "valuation" in st.session_state:
    v, comps = st.session_state["valuation"]
    st.subheader(f"{v['bond_id']} · {v['issuer']} · {v['rating']} · {v['sector']}")
    valuation_panel(v)
    st.subheader("Method comparison")
    names = {"deterministic_baseline": "Rating-matrix DCF", "comparables": "Comparable bonds",
             "ml_hybrid": "ML hybrid (served)", "supplied_yield": "Your yield (DCF)"}
    rows = [{"method": names[k], "value": m["value"]} for k, m in v["methods"].items() if m and m["value"] is not None]
    fig = go.Figure(go.Scatter(x=[r["value"] for r in rows], y=[r["method"] for r in rows], mode="markers",
                               marker=dict(size=14, color=ACCENT)))
    if v["lower_bound"] is not None:
        fig.add_vrect(x0=v["lower_bound"], x1=v["upper_bound"], opacity=0.15, fillcolor=ACCENT, line_width=0)
    fig.update_layout(title="Values by method; shaded band is the prediction interval")
    show(fig, 280)
    st.subheader("Comparable observations used")
    st.dataframe(pd.DataFrame(comps["comparables"]), hide_index=True, width="stretch")
    with st.expander("Liquidity score components"):
        st.json(v["liquidity"])
    st.caption("A prediction interval describes where a realised price is expected to fall. It is not a confidence "
               "interval on a parameter, and coverage is marginal across bonds, not guaranteed for this one.")
