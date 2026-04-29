from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from dashboard.utils.data_loader import load_dashboard_data

st.set_page_config(page_title="Alerts & Automation", layout="wide", page_icon="🚨")

st.markdown("# 🚨 Alerts & Automation")
st.caption("High-demand alerts, anomalies, and driver assignment recommendations.")

data = load_dashboard_data()
alerts = data["alerts"].copy()
assignments = data["assignments"].copy()

c1, c2, c3 = st.columns(3)
c1.metric("High-Demand Cells", f"{len(alerts):,}")
c2.metric("Areas Affected", f"{alerts['area_name'].nunique() if 'area_name' in alerts.columns else 0}")
c3.metric("Assignment Records", f"{len(assignments):,}")

st.divider()

if not alerts.empty and "area_name" in alerts.columns:
    st.markdown("### 🔴 Demand Alerts by Area")
    by_area = alerts.groupby("area_name", as_index=False).size().rename(columns={"size": "alerts"})
    fig = px.bar(
        by_area.sort_values("alerts", ascending=False),
        x="area_name",
        y="alerts",
        color="alerts",
        color_continuous_scale="Reds",
        template="plotly_white",
        title="High-Demand Alert Volume by Area",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📋 Active High-Demand Cells")
    show_cols = [c for c in ["hour_bucket", "area_name", "orders_count", "predicted_orders"] if c in alerts.columns]
    st.dataframe(
        alerts[show_cols].sort_values("predicted_orders" if "predicted_orders" in show_cols else show_cols[0], ascending=False),
        use_container_width=True,
    )
else:
    st.info("No alerts generated.")

st.divider()

st.markdown("### 👥 Driver Assignment Recommendations")
if not assignments.empty:
    fig = px.bar(
        assignments.sort_values("orders_per_driver", ascending=False),
        x="area_name",
        y="orders_per_driver",
        color="orders_per_driver",
        color_continuous_scale="OrRd",
        template="plotly_white",
        title="Workload Pressure by Area (Orders per Driver)",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(assignments, use_container_width=True)
else:
    st.info("No assignment recommendations available.")

st.markdown("### ⚙️ Configurable Threshold")
threshold = st.slider("Anomaly Z-Score Threshold", 1.5, 4.0, 2.5, 0.1)
st.caption(f"Currently active threshold: **|z| > {threshold}** (configurable in production system).")
