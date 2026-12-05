"""BondIQ dashboard entry point: streamlit run frontend/app.py"""
import streamlit as st

from common import CSS, call

st.set_page_config(page_title="BondIQ", page_icon="◆", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
pages = [st.Page(f"views/{f}.py", title=t, url_path=f, default=f == "overview") for f, t in [
    ("overview", "Overview"), ("valuation", "Bond Valuation"), ("explorer", "Portfolio Explorer"),
    ("stress", "Liquidity Stress Lab"), ("explain", "Explainable AI"), ("scenario", "Scenario Simulator"),
    ("monitoring", "Model Monitoring"), ("data", "Data Management")]]
nav = st.navigation(pages)
health = call("GET", "health")
st.sidebar.markdown("### ◆ BondIQ")
st.sidebar.caption("Explainable bond valuation with uncertainty calibration and liquidity intelligence.")
st.sidebar.caption(f"Model {health['model_version']}")
if health["dataset"] == "SYNTHETIC":
    st.sidebar.warning("SYNTHETIC training data. Not market observations.")
nav.run()
