import pandas as pd
import plotly.express as px
import streamlit as st

from common import call, header, portfolio, show

header("Overview", "Latest estimates for every stored bond (90% prediction level).")
p = portfolio()
m = call("GET", "model/metrics")
cal = call("GET", "model/calibration")["uncertainty"]["0.90"]
served = m["comparison"][m["meta"]["served_model"]]["test_seen"]
a, b, c, d = st.columns(4)
a.metric("Bonds analysed", f"{len(p):,}")
b.metric("Mean estimated value per 100 face", f"{p.value_per_100.mean():.2f}")
c.metric("Test price MAE per 100 (seen issuers)", f"{served['price_per_100']['mae']:.3f}")
d.metric("Measured coverage at 90% nominal", f"{cal['seen']['normalized_conformal (served)']['coverage']:.1%}",
         f"unseen issuers {cal['unseen']['normalized_conformal (served)']['coverage']:.1%}", delta_color="off")
left, right = st.columns(2)
with left:
    counts = p.liquidity_class.value_counts().reindex(["High", "Moderate", "Low", "Very Low"]).fillna(0)
    show(px.bar(x=counts.index, y=counts.values, labels={"x": "Liquidity class", "y": "Bonds"}, title="Liquidity distribution"))
with right:
    r = p.reliability.value_counts().reindex(["High", "Moderate", "Low", "Unreliable"]).fillna(0)
    show(px.bar(x=r.index, y=r.values, labels={"x": "Reliability", "y": "Bonds"}, title="Reliability status"))
st.subheader("Data quality (training file)")
q = m["data_quality"]
cols = st.columns(5)
for col, (label, key) in zip(cols, [("Rows accepted", "rows_accepted"), ("Rows rejected", "rows_rejected"),
                                     ("Duplicates", "duplicates"), ("Outliers flagged", "outliers_flagged"),
                                     ("Rows with optional gaps", "rows_with_imputable_gaps")]):
    col.metric(label, f"{q[key]:,}")
st.subheader("Recent valuations")
recent = call("GET", "valuations/recent", params={"limit": 15})["valuations"]
if recent:
    st.dataframe(pd.DataFrame(recent)[["created_at", "bond_id", "rating", "estimated_fair_value", "lower_bound",
                                       "upper_bound", "face_value", "reliability_status"]], hide_index=True, width="stretch")
else:
    st.write("No valuations logged yet.")
