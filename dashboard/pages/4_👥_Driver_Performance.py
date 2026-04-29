from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from dashboard.utils.data_loader import load_dashboard_data

st.set_page_config(page_title="Driver Performance", layout="wide", page_icon="👥")

st.markdown("# 👥 Driver Performance")
st.caption("Driver scorecards, segmentation, and leaderboard.")

drivers = load_dashboard_data()["drivers"].copy()
if drivers.empty:
    st.warning("No driver data found.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Drivers", f"{len(drivers):,}")
c2.metric("Avg Composite Score", f"{drivers['composite_score'].mean():.1f}")
if "cluster" in drivers.columns:
    elite = int((drivers["cluster"] == "Elite").sum())
    needs = int((drivers["cluster"] == "Needs Improvement").sum())
    c3.metric("Elite Drivers", f"{elite}")
    c4.metric("Needs Improvement", f"{needs}")

st.divider()

st.markdown("### 🏆 Top 10 Leaderboard")
cols = ["rank", "driver_id", "driver_name", "vehicle_type", "primary_area",
        "total_deliveries", "avg_delivery_time", "on_time_rate",
        "avg_rating", "composite_score", "cluster"]
cols = [c for c in cols if c in drivers.columns]
top10 = drivers.head(10)[cols].rename(columns={c: c.replace("_", " ").title() for c in cols})
st.dataframe(
    top10.style.format(
        {
            "Avg Delivery Time": "{:.2f}",
            "On Time Rate": "{:.2%}",
            "Avg Rating": "{:.2f}",
            "Composite Score": "{:.1f}",
        }
    ),
    use_container_width=True,
)

c1, c2 = st.columns(2)
with c1:
    st.markdown("### 📊 Composite Score Distribution")
    fig = px.histogram(
        drivers,
        x="composite_score",
        nbins=20,
        color="cluster" if "cluster" in drivers.columns else None,
        template="plotly_white",
        title="Distribution of Composite Performance Score",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    if "cluster" in drivers.columns:
        st.markdown("### 🧩 Cluster Segmentation")
        cluster_counts = drivers["cluster"].value_counts().reset_index()
        cluster_counts.columns = ["cluster", "drivers"]
        fig = px.pie(
            cluster_counts,
            names="cluster",
            values="drivers",
            template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Set2,
            title="Driver Cluster Mix",
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

if {"on_time_rate", "avg_rating"}.issubset(drivers.columns):
    st.markdown("### 🎯 Performance Map (On-Time Rate vs Rating)")
    fig = px.scatter(
        drivers,
        x="on_time_rate",
        y="avg_rating",
        color="cluster" if "cluster" in drivers.columns else None,
        size="total_deliveries" if "total_deliveries" in drivers.columns else None,
        hover_data=["driver_id", "driver_name"] if "driver_name" in drivers.columns else ["driver_id"],
        template="plotly_white",
        title="Driver Quality Quadrant",
    )
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

with st.expander("📋 Full Driver Table"):
    st.dataframe(drivers, use_container_width=True)
