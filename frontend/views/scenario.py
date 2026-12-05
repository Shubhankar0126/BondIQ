import pandas as pd
import plotly.express as px
import streamlit as st

from common import call, header, money, pick_bond, show
from src_ratings import RATINGS

header("Scenario Simulator", "Change inputs and fully revalue: new cash flows, features, spread and interval.")
bond_id = pick_bond("scn_bond")
base = call("GET", f"valuation/{bond_id}")
a, b, c = st.columns(3)
shift = a.slider("Parallel rate shift (bps)", -300, 500, 100, 25)
stress = b.slider("Liquidity deterioration (%)", 0, 90, 0, 5)
rating = c.selectbox("Credit rating", ["(unchanged)", *RATINGS])
coupon = a.number_input("Coupon % (blank = unchanged)", 0.0, 100.0, value=None)
years = b.number_input("Remaining years (blank = unchanged)", 0.1, 40.0, value=None)
name = c.text_input("Scenario name", "Scenario A")
changes = {"rate_shift_bps": shift, "liquidity_stress": stress / 100,
           "rating": None if rating == "(unchanged)" else rating,
           "coupon_rate": None if coupon is None else coupon / 100, "remaining_years": years}
saved = st.session_state.setdefault("scenarios", [])
if st.button("Revalue and add to comparison", type="primary"):
    r = call("POST", "scenario/simulate", json={"bond_id": bond_id, "changes": changes})
    saved.append({"name": name, "bond_id": bond_id, **r})
if st.button("Clear comparison", disabled=not saved):
    saved.clear()
    st.rerun()
mine = [s for s in saved if s["bond_id"] == bond_id]
if not mine:
    st.info(f"Base estimate {money(base['estimated_fair_value'])}. Add a scenario to compare.")
    st.stop()
last = mine[-1]
x, y, z, w = st.columns(4)
s = last["scenario"]
x.metric("Scenario value", money(s["estimated_fair_value"]), f"{last['delta']['value']:+,.2f}")
y.metric("Yield", f"{s['estimated_yield']:.3%}", f"{last['delta']['yield_bps']:+.0f} bps", delta_color="inverse")
z.metric("Modified duration", f"{s['modified_duration']:.2f}", f"{last['delta']['modified_duration']:+.2f}", delta_color="off")
w.metric("Risk class", s["risk_class"], f"base: {last['base']['risk_class']}", delta_color="off")
st.caption(f"Rate shift alone on the unchanged bond: {last['delta']['rate_effect_on_base_bond']:+,.2f}. "
           "Rate shocks hold the model spread constant.")
fields = ["estimated_fair_value", "lower_bound", "upper_bound", "interval_width", "estimated_yield",
          "modified_duration", "risk_class", "reliability_status"]
table = {"Base": {k: last["base"][k] for k in fields}}
for i, m in enumerate(mine, 1):
    table[f"{i}. {m['name']}"] = {k: m["scenario"][k] for k in fields}
t = pd.DataFrame(table)
st.dataframe(t.astype(str), width="stretch")
plot = t.T.reset_index()
show(px.scatter(plot, x="index", y="estimated_fair_value",
                error_y=(plot.upper_bound - plot.estimated_fair_value).astype(float),
                error_y_minus=(plot.estimated_fair_value - plot.lower_bound).astype(float),
                labels={"index": ""}, title="Value and 90% prediction interval by scenario"))
for reason in s["out_of_distribution"]:
    st.warning("Extrapolation: " + reason)
