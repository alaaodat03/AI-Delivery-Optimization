"""Dashboard data loading helpers."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import DATA_PATHS, MODEL_PATHS


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame]:
    data: dict[str, pd.DataFrame] = {}
    data["orders"] = pd.read_csv(DATA_PATHS["processed"] / "orders_clean.csv", parse_dates=["order_timestamp"])
    data["features"] = pd.read_csv(DATA_PATHS["processed"] / "demand_features.csv", parse_dates=["hour_bucket"])
    data["drivers"] = pd.read_csv(DATA_PATHS["exports"] / "driver_scorecard.csv")
    data["predictions"] = pd.read_csv(DATA_PATHS["exports"] / "predictions.csv", parse_dates=["hour_bucket"])
    data["routes"] = pd.read_csv(DATA_PATHS["exports"] / "route_optimization_summary.csv")
    data["alerts"] = pd.read_csv(DATA_PATHS["exports"] / "demand_alerts.csv", parse_dates=["hour_bucket"])
    data["assignments"] = pd.read_csv(DATA_PATHS["exports"] / "driver_assignments.csv")
    metrics_path = MODEL_PATHS["demand_metrics"]
    data["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return data
