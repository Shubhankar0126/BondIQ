import pandas as pd
import streamlit as st

from common import call, header, portfolio

header("Data Management", "Upload a CSV for validation and valuation. Uploads never retrain the model.")
columns = ["bond_id", "issuer", "face_value", "coupon_rate", "coupon_frequency", "day_count", "issue_date",
           "maturity_date", "rating", "sector", "currency", "observation_date", "market_price", "trades_90d",
           "bid_ask_bps", "days_since_last_trade", "volume_90d", "issue_size"]
example = ["UPLOAD_001", "New Issuer Ltd", 10000, 0.085, 2, "30/360", "2023-03-15", "2031-03-15", "AA", "Power",
           "INR", "2026-11-30", "", 12, 60, 15, 11, 250]
st.download_button("Download CSV template", pd.DataFrame([example], columns=columns).to_csv(index=False),
                   "bondiq_template.csv", "text/csv")
file = st.file_uploader("CSV file (max 5 MB)", type="csv")
save = st.checkbox("Store accepted rows", value=True)
if st.button("Validate file", type="primary", disabled=file is None):
    st.session_state["upload"] = call("POST", "bonds/upload", params={"save": save},
                                      files={"file": (file.name, file.getvalue(), "text/csv")})
if "upload" in st.session_state:
    u = st.session_state["upload"]
    r = u["report"]
    cols = st.columns(5)
    for col, key in zip(cols, ["rows_received", "rows_accepted", "rows_rejected", "duplicates", "outliers_flagged"]):
        col.metric(key.replace("_", " ").capitalize(), r[key])
    st.write(f"Stored rows: {u['stored_rows']}. Critical missing: {r['critical_missing']}. Invalid: {r['invalid']}. "
             f"Rows with optional gaps: {r['rows_with_imputable_gaps']}.")
    if u["skipped_sample_id_conflicts"]:
        st.warning("Skipped IDs that collide with sample bonds: " + ", ".join(u["skipped_sample_id_conflicts"]))
    if r["missing_by_column"]:
        st.markdown("**Missing data by column**")
        st.dataframe(pd.Series(r["missing_by_column"], name="missing"))
    if u["rejected_preview"]:
        st.markdown("**Rejected rows and reasons**")
        st.dataframe(pd.DataFrame(u["rejected_preview"]).astype(str), hide_index=True, width="stretch")
st.subheader("Training file quality report")
q = call("GET", "model/metrics")["data_quality"]
st.json(q)
st.subheader("Stored universe statistics")
st.dataframe(portfolio().describe().round(3), width="stretch")
