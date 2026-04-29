from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from dashboard.utils.data_loader import load_dashboard_data

st.set_page_config(page_title="Demand Prediction", layout="wide", page_icon="🤖")

st.markdown("# 🤖 Demand Prediction")
st.caption("Compare model performance and inspect predicted vs actual demand.")

data = load_dashboard_data()
pred = data["predictions"].copy()
metrics = data.get("metrics", {})

if metrics and "metrics" in metrics:
    winner = metrics.get("winner", "—")
    rows = []
    for model_name, scores in metrics["metrics"].items():
        rows.append(
            {
                "Model": model_name.replace("_", " ").title(),
                "MAE": float(scores.get("MAE", 0)),
                "RMSE": float(scores.get("RMSE", 0)),
                "MAPE (%)": float(scores.get("MAPE", 0)),
                "R²": float(scores.get("R2", 0)),
                "CV R²": float(scores.get("cv_r2_mean", 0)),
            }
        )
    metrics_df = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)

    best = metrics_df.iloc[0]

    st.markdown("### 🏆 Best Model Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Winning Model", str(winner).replace("_", " ").title())
    c2.metric("R² Score", f"{best['R²']:.3f}")
    c3.metric("MAE", f"{best['MAE']:.3f}")
    c4.metric("RMSE", f"{best['RMSE']:.3f}")

    st.markdown("### 📊 Model Leaderboard")
    st.dataframe(
        metrics_df.style.format(
            {"MAE": "{:.3f}", "RMSE": "{:.3f}", "MAPE (%)": "{:.2f}", "R²": "{:.3f}", "CV R²": "{:.3f}"}
        ).background_gradient(subset=["R²"], cmap="Greens"),
        use_container_width=True,
    )

    st.markdown("### 📉 Model Comparison")
    fig_cmp = px.bar(
        metrics_df,
        x="Model",
        y=["MAE", "RMSE"],
        barmode="group",
        template="plotly_white",
        color_discrete_sequence=["#1f77b4", "#ff7f0e"],
        title="Error Metrics by Model (lower is better)",
    )
    fig_cmp.update_layout(height=380, legend_title_text="")
    st.plotly_chart(fig_cmp, use_container_width=True)
else:
    st.warning("Model metrics not found. Please run the pipeline first.")

st.divider()
st.markdown("### 🔮 Predicted vs Actual Demand")

areas = sorted(pred["area_name"].unique())
sel_area = st.selectbox("Area", areas, index=0)
sub = pred[pred["area_name"] == sel_area].sort_values("hour_bucket")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=sub["hour_bucket"],
        y=sub["orders_count"],
        name="Actual",
        mode="lines",
        line=dict(color="#1f77b4", width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=sub["hour_bucket"],
        y=sub["predicted_orders"],
        name="Predicted",
        mode="lines",
        line=dict(color="#ff7f0e", width=2, dash="dot"),
    )
)
fig.update_layout(
    title=f"Hourly Demand — {sel_area}",
    template="plotly_white",
    xaxis_title="Time",
    yaxis_title="Orders",
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### 🧠 Quick Forecast Tool")
with st.form("forecast_form"):
    c1, c2, c3 = st.columns(3)
    area_input = c1.selectbox("Area", areas, key="quick_area")
    hour_input = c2.slider("Hour of day", 0, 23, 19)
    is_weekend = c3.selectbox("Day type", ["Weekday", "Weekend"])
    submitted = st.form_submit_button("Estimate Demand")
    if submitted:
        baseline = pred[pred["area_name"] == area_input]["predicted_orders"].mean()
        weekend_mult = 1.6 if is_weekend == "Weekend" else 1.0
        peak_mult = 1.8 if hour_input in {12, 13, 19, 20, 21} else 1.0
        estimate = baseline * weekend_mult * peak_mult
        st.success(f"Estimated demand for {area_input} at {hour_input:02d}:00 ({is_weekend}): **{estimate:.1f} orders/hour**")
