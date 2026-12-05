import pandas as pd
import plotly.express as px
import streamlit as st

from common import call, header, show

header("Model Monitoring", "Held-out accuracy, interval coverage and input drift.")
m = call("GET", "model/metrics")
cal = call("GET", "model/calibration")
meta = m["meta"]
a, b, c, d = st.columns(4)
a.metric("Model version", meta["model_version"])
b.metric("Last trained (UTC)", meta["trained_at"][:16].replace("T", " "))
c.metric("Dataset version", meta["dataset_sha256"][:12])
d.metric("Dataset type", meta["dataset_label"])
st.subheader("Model comparison")
split = st.selectbox("Evaluation split", ["test_seen", "test_unseen", "val"])
rows = [{"model": k, "spread MAE bps": v[split]["spread_bps"]["mae"], "spread RMSE bps": v[split]["spread_bps"]["rmse"],
         "spread R2": v[split]["spread_bps"]["r2"], "price MAE /100": v[split]["price_per_100"]["mae"],
         "price RMSE /100": v[split]["price_per_100"]["rmse"], "price R2": v[split]["price_per_100"]["r2"]}
        for k, v in m["comparison"].items()]
st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
st.subheader("Interval calibration on the test window")
rows = [{"nominal": float(lvl), "issuers": g, "method": name, "coverage": r["coverage"],
         "mean width bps": r["mean_width"], "n": r["n"]}
        for lvl, groups in cal["uncertainty"].items() for g, res in groups.items()
        for name, r in res.items() if name != "n_calibration"]
t = pd.DataFrame(rows)
group = st.radio("Issuer group", ["seen", "unseen"], horizontal=True)
fig = px.line(t[t.issuers == group], x="nominal", y="coverage", color="method", markers=True,
              title="Measured vs nominal coverage")
fig.add_shape(type="line", x0=0.8, y0=0.8, x1=0.95, y1=0.95, line=dict(dash="dot", color="#8b98b0"))
show(fig, 380)
st.dataframe(t[t.issuers == group].drop(columns="issuers").round(3), hide_index=True, width="stretch")
for w in cal["warnings"]:
    st.warning(w)
diag = cal["exchangeability_diagnostic"]
st.caption(f"{cal['interpretation']} Diagnostic: with calibration and test months shuffled together, mean coverage at "
           f"90% is {diag['mean_coverage_shuffled']:.1%}.")
st.subheader("Actual vs predicted over time (test labels)")
mon = pd.DataFrame(m["monthly"])
l, r = st.columns(2)
with l:
    show(px.line(mon, x="month", y=["mae", "rmse"], markers=True, title="Price error per 100 face"))
with r:
    f = px.line(mon, x="month", y="coverage_90", markers=True, title="Coverage of 90% intervals")
    f.add_hline(y=0.9, line_dash="dot")
    show(f)
st.subheader("Input drift")
source = st.radio("Compare training window against", ["test_window", "uploads"], horizontal=True,
                  format_func=lambda s: {"test_window": "Latest test window", "uploads": "Uploaded bonds"}[s])
dr = call("GET", "model/drift", params={"source": source})
{"Normal": st.success, "Potential drift": st.warning, "Significant drift": st.error}.get(dr["status"], st.info)(
    f"{dr['status']} (current rows: {dr['n_current']}). {dr['note']}")
if dr["features"]:
    f = pd.DataFrame(dr["features"])
    show(px.bar(f, x="feature", y="psi", color="status", title="Population Stability Index",
                color_discrete_map={"Normal": "#35c79a", "Potential drift": "#e5b454", "Significant drift": "#e5686b"}))
    st.dataframe(f[["feature", "psi", "ks_statistic", "reference_mean", "current_mean", "status", "action"]], hide_index=True, width="stretch")
    st.caption("rf_rate, age and curve_slope move with calendar time, so drift there is expected.")
