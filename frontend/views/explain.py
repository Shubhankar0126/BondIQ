import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import BAD, GOOD, call, header, money, pick_bond, show

header("Explainable AI", "SHAP attribution of the served model's yield spread. Positive spread contributions lower price.")
bond_id = pick_bond("xai_bond")
if st.button("Explain valuation", type="primary"):
    st.session_state["xai"] = call("POST", "explain", json={"bond_id": bond_id})
if "xai" in st.session_state:
    e = st.session_state["xai"]
    t = pd.DataFrame(e["contributions"])
    st.subheader(e["bond_id"])
    a, b, c = st.columns(3)
    a.metric("Model price", money(e["model_price"]))
    b.metric("Rating-matrix baseline price", money(e["baseline"]["price"]))
    c.metric("Difference", money(e["baseline"]["model_minus_baseline_price"]),
             f"spread {e['baseline']['model_minus_baseline_spread_bps']:+.1f} bps", delta_color="off")
    top = t.head(8)
    rest = t.iloc[8:].spread_bps.sum()
    fig = go.Figure(go.Waterfall(
        x=["Model base", *top.feature, "all others", "Prediction"],
        measure=["absolute"] + ["relative"] * 9 + ["total"],
        y=[e["base_spread_bps"], *top.spread_bps, rest, 0],
        increasing=dict(marker=dict(color=BAD)), decreasing=dict(marker=dict(color=GOOD))))
    fig.update_layout(title="Spread waterfall (bps)")
    show(fig, 420)
    l, r = st.columns(2)
    cols = ["feature", "value", "spread_bps", "price_effect"]
    l.markdown("**Largest downward pressure on price**")
    l.dataframe(pd.DataFrame(e["top_spread_increasing"], columns=cols), hide_index=True, width="stretch")
    r.markdown("**Largest upward pressure on price**")
    r.dataframe(pd.DataFrame(e["top_spread_decreasing"], columns=cols), hide_index=True, width="stretch")
    st.caption(f"{e['note']} Price effects are sequential and depend on ordering. Additivity error: "
               f"{e['additivity_error_bps']:.2e} bps. The baseline is a separate rating-only method; "
               "the waterfall starts from the model's own average spread.")
st.subheader("Global feature importance")
g = pd.DataFrame(call("GET", "model/importance")["importance"])
show(px.bar(g.iloc[::-1], x="mean_abs_spread_bps", y="feature", orientation="h",
            title="Mean |SHAP| on training sample (bps)"), 460)
