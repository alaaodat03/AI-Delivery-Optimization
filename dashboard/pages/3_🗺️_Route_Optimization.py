from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from dashboard.utils.data_loader import load_dashboard_data

st.set_page_config(page_title="Route Optimization", layout="wide", page_icon="🗺️")

st.markdown("# 🗺️ Route Optimization")
st.caption("Compare routing algorithms on delivery batches.")

data = load_dashboard_data()
routes = data["routes"].copy()

if routes.empty:
    st.warning("No route optimization data found. Please run the pipeline first.")
    st.stop()

best = routes.sort_values("distance_km").iloc[0]
worst = routes.sort_values("distance_km", ascending=False).iloc[0]
saving_pct = (worst["distance_km"] - best["distance_km"]) / worst["distance_km"] * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best Algorithm", str(best["algorithm"]).title())
c2.metric("Best Distance (km)", f"{best['distance_km']:.2f}")
c3.metric("Distance Saved", f"{worst['distance_km'] - best['distance_km']:.2f} km", f"{saving_pct:.1f}% vs worst")
c4.metric("Avg Runtime (ms)", f"{routes['runtime_ms'].mean():.2f}")

st.divider()

st.markdown("### 📊 Algorithm Comparison")
fig = px.bar(
    routes,
    x="algorithm",
    y="distance_km",
    color="algorithm",
    template="plotly_white",
    text_auto=".2f",
    title="Route Distance by Algorithm",
)
fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
st.plotly_chart(fig, use_container_width=True)

st.markdown("### ⏱️ Algorithm Runtime")
fig_rt = px.bar(
    routes,
    x="algorithm",
    y="runtime_ms",
    color="algorithm",
    template="plotly_white",
    text_auto=".2f",
    title="Runtime by Algorithm (ms)",
    color_discrete_sequence=px.colors.qualitative.Set2,
)
fig_rt.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
st.plotly_chart(fig_rt, use_container_width=True)

st.markdown("### 📋 Algorithm Details")
display = routes.copy()
display.columns = [c.replace("_", " ").title() for c in display.columns]
st.dataframe(display.style.format({"Distance Km": "{:.3f}", "Runtime Ms": "{:.3f}"}), use_container_width=True)

map_path = ROOT_DIR / "reports" / "figures" / "route_optimization_map.html"
if map_path.exists():
    st.markdown("### 🌍 Optimized Route Map")
    st.components.v1.html(map_path.read_text(encoding="utf-8"), height=500, scrolling=True)
