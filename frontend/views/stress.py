import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ACCENT, call, header, money, pick_bond, show

header("Liquidity Stress Lab", "Deteriorate observed liquidity indicators and re-run the trained model.")
bond_id = pick_bond("stress_bond")
levels = st.multiselect("Deterioration levels", [10, 20, 30, 50, 70, 90], default=[10, 20, 30, 50],
                        format_func=lambda x: f"{x}%")
if st.button("Run stress test", type="primary", disabled=not levels):
    st.session_state["stress"] = call("POST", "stress-test", json={"bond_id": bond_id, "severities": [x / 100 for x in sorted(levels)]})
if "stress" in st.session_state:
    r = st.session_state["stress"]
    base, t = r["base"], pd.DataFrame(r["stresses"])
    st.subheader(base["bond_id"])
    a, b, c = st.columns(3)
    a.metric("Original estimate", money(base["estimated_fair_value"]))
    b.metric("Most severe stressed estimate", money(t.stressed_value.iloc[-1]), f"{t.change_pct.iloc[-1]:.2f}%")
    c.metric("Liquidity score under that stress", f"{t.liquidity_score.iloc[-1]:.0f}", f"{t.liquidity_score_change.iloc[-1]:.1f}")
    x = ["Base"] + [f"{s:.0%}" for s in t.severity]
    mid = [base["estimated_fair_value"], *t.stressed_value]
    hi = [base["upper_bound"], *t.upper_bound]
    lo = [base["lower_bound"], *t.lower_bound]
    fig = go.Figure()
    if None not in hi:
        fig.add_scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False)
        fig.add_scatter(x=x, y=lo, mode="lines", fill="tonexty", fillcolor="rgba(77,163,255,0.18)", line=dict(width=0), name="90% prediction interval")
    fig.add_scatter(x=x, y=mid, mode="lines+markers", name="Estimate", line=dict(color=ACCENT))
    fig.update_layout(title="Valuation sensitivity to liquidity deterioration")
    show(fig, 380)
    show(go.Figure(go.Bar(x=x, y=[base["liquidity"]["score"], *t.liquidity_score])).update_layout(title="Liquidity score"), 260)
    st.dataframe(t.drop(columns="extrapolation_details"), hide_index=True, width="stretch")
    for row in r["stresses"]:
        if row["extrapolation_risk"]:
            st.warning(f"Extrapolation risk at {row['severity']:.0%}: " + "; ".join(row["extrapolation_details"]))
    for n in r["notes"]:
        st.caption(n)
    st.caption("Tree models respond in steps, so a small stress can leave value unchanged. Extra exit cost "
               "(half the bid-ask widening) is shown separately and not added to fair value.")
