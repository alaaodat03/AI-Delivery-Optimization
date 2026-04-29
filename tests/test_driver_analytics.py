"""Unit tests for the driver analytics module."""
import pandas as pd

from src.driver_analytics import build_scorecard, cluster_drivers


def _fake_drivers():
    return pd.DataFrame({
        "driver_id":           [f"D{i}" for i in range(8)],
        "vehicle_type":        ["car"] * 8,
        "total_orders":        [100, 200, 150, 80, 50, 220, 30, 180],
        "avg_delivery_min":    [20, 18, 22, 25, 30, 17, 35, 19],
        "success_rate":        [0.95, 0.97, 0.93, 0.90, 0.85, 0.98, 0.80, 0.96],
        "avg_customer_rating": [4.5, 4.7, 4.3, 4.1, 3.9, 4.8, 3.7, 4.6],
        "total_revenue_sar":   [4000, 8000, 6000, 3200, 2000, 8800, 1200, 7200],
        "on_time_rate":        [0.85, 0.92, 0.78, 0.70, 0.65, 0.95, 0.55, 0.88],
    })


def test_scorecard_produces_scores_in_range():
    sc = build_scorecard(_fake_drivers())
    assert sc["performance_score"].between(0, 100).all()
    assert sc["rank"].iloc[0] == 1
    assert sc["performance_score"].is_monotonic_decreasing


def test_cluster_assigns_three_named_groups():
    sc = build_scorecard(_fake_drivers())
    sc = cluster_drivers(sc, n_clusters=3)
    assert set(sc["cluster"]) <= {"Elite", "Average", "Struggling"}
    assert sc["cluster_id"].nunique() == 3
