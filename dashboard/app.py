"""Main Streamlit app entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from dashboard.utils.data_loader import load_dashboard_data
from dashboard.utils.styling import apply_styles

st.set_page_config(page_title="AI Delivery Optimization", layout="wide", page_icon="🚚")
apply_styles()

with st.sidebar:
    st.markdown("## 🚚 AI Delivery Optimization")
    st.caption("Production-grade demand & operations platform.")
    st.divider()
    st.markdown(
        """
        **Pages**
        - 📊 Demand Analytics
        - 🤖 Demand Prediction
        - 🗺️ Route Optimization
        - 👥 Driver Performance
        - 🚨 Alerts & Automation
        """
    )
    st.divider()
    st.caption("Built with Python · Pandas · Scikit-learn · XGBoost · Streamlit")

st.markdown(
    """
    <div style="padding: 1.4rem 1.6rem; border-radius: 14px;
         background: linear-gradient(135deg,#1f3b70,#2d5fa3);
         color: #fff; margin-bottom: 1rem;">
        <h1 style="margin:0; font-size:2rem;">🚚 AI-Powered Delivery Optimization</h1>
        <p style="margin:0.4rem 0 0 0; font-size:1.05rem; opacity:0.92;">
            End-to-end ML platform: demand forecasting · route optimization ·
            driver analytics · operations automation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

data = load_dashboard_data()
orders = data["orders"]
drivers = data["drivers"]
predictions = data["predictions"]
routes = data["routes"]

delivered = int((orders["order_status"] == "delivered").sum())
success_rate = delivered / max(len(orders), 1) * 100
revenue = orders["order_value"].sum()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Orders", f"{len(orders):,}")
col2.metric("Delivered", f"{delivered:,}", f"{success_rate:.1f}% success")
col3.metric("Avg Order Value", f"{orders['order_value'].mean():.2f} JOD")
col4.metric("Total Revenue", f"{revenue/1000:,.1f}K JOD")
col5.metric("Active Drivers", f"{len(drivers):,}")

st.markdown("### 📈 Operational Snapshot")
left, right = st.columns([2, 1])

with left:
    daily = (
        orders.assign(date=orders["order_timestamp"].dt.date)
        .groupby("date", as_index=False)["order_id"]
        .count()
        .rename(columns={"order_id": "orders"})
    )
    fig = px.area(
        daily,
        x="date",
        y="orders",
        title="Daily Order Volume",
        template="plotly_white",
        color_discrete_sequence=["#1f77b4"],
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    if not routes.empty:
        best_row = routes.sort_values("distance_km").iloc[0]
        st.metric("Best Routing Strategy", str(best_row["algorithm"]).title(), f"{best_row['distance_km']:.2f} km")
    if "cluster" in drivers.columns:
        elite = int((drivers["cluster"] == "Elite").sum())
        st.metric("Elite Drivers", f"{elite}")
    st.metric("Forecast Rows", f"{len(predictions):,}")

st.info("👈 Use the sidebar to navigate analytics, predictions, routing, and alerts.")
