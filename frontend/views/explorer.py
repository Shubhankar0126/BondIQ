import plotly.express as px
import streamlit as st

from common import header, portfolio, show
from src_ratings import RATINGS

header("Portfolio & Bond Explorer", "Filter the stored universe and compare bonds. Values are per 100 face.")
p = portfolio()
a, b, c = st.columns(3)
sectors = a.multiselect("Sector", sorted(p.sector.unique()))
ratings = b.multiselect("Rating", [r for r in RATINGS if r in set(p.rating)])
liq = c.multiselect("Liquidity", ["High", "Moderate", "Low", "Very Low"])
years = st.slider("Remaining years", 0.0, float(p.remaining_years.max()) + 0.5, (0.0, float(p.remaining_years.max()) + 0.5))
f = p[p.remaining_years.between(*years)]
for col, sel in (("sector", sectors), ("rating", ratings), ("liquidity_class", liq)):
    if sel:
        f = f[f[col].isin(sel)]
if f.empty:
    st.warning("No bonds match these filters.")
    st.stop()
st.caption(f"{len(f)} bonds")
l, r = st.columns(2)
with l:
    counts = f.rating.value_counts().reindex([x for x in RATINGS if x in set(f.rating)])
    show(px.bar(x=counts.index, y=counts.values, labels={"x": "Rating", "y": "Bonds"}, title="Credit rating distribution"))
    exposure = f.assign(v=f.value_per_100 * f.face_value / 100).groupby("sector").v.sum().reset_index()
    show(px.pie(exposure, names="sector", values="v", hole=0.55, title="Sector exposure (one unit of each bond)"))
with r:
    show(px.histogram(f, x="remaining_years", nbins=20, title="Maturity profile"))
    show(px.histogram(f, x="liquidity_score", color="liquidity_class", nbins=25, title="Liquidity scores"))
show(px.scatter(f, x="remaining_years", y="spread_bps", color="rating", hover_name="bond_id",
                title="Estimated spread vs maturity"), 420)
st.subheader("Compare bonds")
chosen = st.multiselect("Select up to 5", f.bond_id.tolist(), default=f.bond_id.head(2).tolist(), max_selections=5)
if chosen:
    sel = f[f.bond_id.isin(chosen)]
    st.dataframe(sel.set_index("bond_id").T.astype(str), width="stretch")
    show(px.scatter(sel, x="bond_id", y="value_per_100", error_y=sel.width_per_100 / 2,
                    title="Estimated value (bars: approximate half-width of 90% interval)"))
st.download_button("Download filtered table (CSV)", f.to_csv(index=False), "bondiq_portfolio.csv", "text/csv")
