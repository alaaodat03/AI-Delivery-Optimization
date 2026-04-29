"""Driver analytics and clustering."""

from __future__ import annotations

import logging
import logging.config

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PATHS, LOGGING_CONFIG, MODEL_PATHS, RANDOM_SEED

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


def build_metrics() -> pd.DataFrame:
    """Compute driver-level performance metrics."""
    deliveries = pd.read_csv(DATA_PATHS["processed"] / "deliveries_clean.csv", parse_dates=["pickup_time", "dropoff_time"])
    drivers = pd.read_csv(DATA_PATHS["processed"] / "drivers_clean.csv")
    orders = pd.read_csv(DATA_PATHS["processed"] / "orders_clean.csv")

    merged = deliveries.merge(orders[["order_id", "order_value"]], on="order_id", how="left")
    merged["active_hour"] = merged["pickup_time"].dt.floor("h")
    merged["on_time"] = (merged["duration_minutes"] <= 35).astype(int)

    metrics = (
        merged.groupby("driver_id", as_index=False)
        .agg(
            total_deliveries=("delivery_id", "count"),
            avg_delivery_time=("duration_minutes", "mean"),
            on_time_rate=("on_time", "mean"),
            total_distance_covered=("distance_km", "sum"),
            avg_rating=("customer_rating", "mean"),
            success_rate=("delivery_status", lambda s: (s == "completed").mean()),
            total_revenue_generated=("order_value", "sum"),
            avg_tip_amount=("tip_amount", "mean"),
            active_hours=("active_hour", "nunique"),
        )
    )
    metrics["orders_per_active_hour"] = metrics["total_deliveries"] / metrics["active_hours"].clip(lower=1)
    metrics = metrics.merge(drivers[["driver_id", "driver_name", "vehicle_type", "primary_area", "rating"]], on="driver_id", how="left")
    return metrics


def compute_score(df: pd.DataFrame) -> pd.DataFrame:
    """Create weighted composite score."""
    frame = df.copy()

    def min_max(series: pd.Series) -> pd.Series:
        s = series.fillna(series.median())
        span = s.max() - s.min()
        return (s - s.min()) / span if span > 0 else pd.Series(0.5, index=s.index)

    frame["score_on_time"] = min_max(frame["on_time_rate"])
    frame["score_rating"] = min_max(frame["avg_rating"])
    frame["score_success"] = min_max(frame["success_rate"])
    frame["score_efficiency"] = min_max(frame["orders_per_active_hour"])
    frame["score_revenue"] = min_max(frame["total_revenue_generated"])

    frame["composite_score"] = (
        frame["score_on_time"] * 0.30
        + frame["score_rating"] * 0.25
        + frame["score_success"] * 0.20
        + frame["score_efficiency"] * 0.15
        + frame["score_revenue"] * 0.10
    ) * 100
    return frame.sort_values("composite_score", ascending=False).reset_index(drop=True)


def cluster_drivers(df: pd.DataFrame) -> tuple[pd.DataFrame, KMeans]:
    """Cluster drivers into performance segments."""
    cols = ["on_time_rate", "avg_rating", "success_rate", "orders_per_active_hour", "total_revenue_generated"]
    x = df[cols].fillna(df[cols].median())
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = KMeans(n_clusters=3, random_state=RANDOM_SEED, n_init=10)
    labels = model.fit_predict(x_scaled)
    out = df.copy()
    out["cluster_id"] = labels

    cluster_rank = out.groupby("cluster_id")["composite_score"].mean().sort_values(ascending=False).index.tolist()
    label_map = {cluster_rank[0]: "Elite", cluster_rank[1]: "Average", cluster_rank[2]: "Needs Improvement"}
    out["cluster"] = out["cluster_id"].map(label_map)
    return out, model


def main() -> None:
    metrics = build_metrics()
    scored = compute_score(metrics)
    clustered, clustering_model = cluster_drivers(scored)
    clustered["rank"] = np.arange(1, len(clustered) + 1)
    DATA_PATHS["exports"].mkdir(parents=True, exist_ok=True)
    clustered.to_csv(DATA_PATHS["exports"] / "driver_scorecard.csv", index=False)
    MODEL_PATHS["driver_clustering"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clustering_model, MODEL_PATHS["driver_clustering"])
    LOGGER.info("Driver analytics exported.")


if __name__ == "__main__":
    main()
