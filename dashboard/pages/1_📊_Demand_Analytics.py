from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from dashboard.utils.data_loader import load_dashboard_data

st.set_page_config(page_title="Demand Analytics", layout="wide", page_icon="📊")

st.markdown("# 📊 Demand Analytics")
st.caption("Explore demand patterns by area, time, and weather context.")

data = load_dashboard_data()
features = data["features"].copy()
orders = data["orders"].copy()

with st.container():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hourly Cells", f"{len(features):,}")
    c2.metric("Areas", f"{features['area_name'].nunique()}")
    c3.metric("Avg Orders / Hour", f"{features['orders_count'].mean():.2f}")
    peak = int(features.loc[features["orders_count"].idxmax(), "orders_count"])
    c4.metric("Peak Hour Volume", f"{peak}")

st.divider()

areas = sorted(features["area_name"].unique())
sel = st.multiselect("Filter Areas", areas, default=areas[:3])
filtered = features[features["area_name"].isin(sel)] if sel else features

st.markdown("### 📈 Hourly Demand Trend")
agg = filtered.groupby(["hour_bucket", "area_name"], as_index=False)["orders_count"].sum()
fig_line = px.line(
    agg,
    x="hour_bucket",
    y="orders_count",
    color="area_name",
    template="plotly_white",
    title="Orders per Hour by Area",
)
fig_line.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
st.plotly_chart(fig_line, use_container_width=True)

c1, c2 = st.columns(2)

with c1:
    st.markdown("### 📅 Day-of-Week Pattern")
    dow = filtered.groupby("day_of_week", as_index=False)["orders_count"].mean()
    dow["day_name"] = dow["day_of_week"].map(
        {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    )
    fig_dow = px.bar(
        dow,
        x="day_name",
        y="orders_count",
        template="plotly_white",
        title="Avg Orders / Hour by Day",
        color="orders_count",
        color_continuous_scale="Blues",
    )
    fig_dow.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig_dow, use_container_width=True)

with c2:
    st.markdown("### ⏰ Hour-of-Day Pattern")
    hod = filtered.groupby("hour", as_index=False)["orders_count"].mean()
    fig_hod = px.bar(
        hod,
        x="hour",
        y="orders_count",
        template="plotly_white",
        title="Avg Orders by Hour of Day",
        color="orders_count",
        color_continuous_scale="Oranges",
    )
    fig_hod.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig_hod, use_container_width=True)

st.markdown("### 🔥 Demand Heatmap (Day × Hour)")
pivot = filtered.pivot_table(index="day_of_week", columns="hour", values="orders_count", aggfunc="mean")
fig_heat = px.imshow(
    pivot,
    aspect="auto",
    color_continuous_scale="YlOrRd",
    template="plotly_white",
    labels={"x": "Hour", "y": "Day of Week", "color": "Avg Orders"},
)
fig_heat.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig_heat, use_container_width=True)

st.markdown("### 🏆 Top Areas")
top_areas = (
    features.groupby("area_name", as_index=False)["orders_count"]
    .sum()
    .sort_values("orders_count", ascending=False)
    .head(10)
)
fig_top = px.bar(
    top_areas,
    x="area_name",
    y="orders_count",
    template="plotly_white",
    color="orders_count",
    color_continuous_scale="Viridis",
    title="Top 10 Areas by Total Orders",
)
fig_top.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
st.plotly_chart(fig_top, use_container_width=True)

with st.expander("📥 Download filtered data"):
    st.download_button(
        "Download CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="demand_analytics_filtered.csv",
        mime="text/csv",
    )
