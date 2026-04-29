"""Automation and alerting module."""

from __future__ import annotations

import json
import logging
import logging.config
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.config import ALERT_THRESHOLDS, DATA_PATHS, LOGGING_CONFIG, REPORTS_DIR

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


class AlertSystem:
    """Generate operational alerts and recommendations."""

    def __init__(self) -> None:
        self.alerts: list[dict[str, Any]] = []
        self.log_path = REPORTS_DIR / "alerts.log"

    def log_alert(self, alert_type: str, message: str, severity: str) -> None:
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "alert_type": alert_type,
            "message": message,
            "severity": severity,
        }
        self.alerts.append(record)

    def high_demand_alert(self, predictions: pd.DataFrame, threshold: float) -> pd.DataFrame:
        cutoff = predictions["predicted_orders"].quantile(threshold)
        high = predictions[predictions["predicted_orders"] >= cutoff].copy()
        for row in high.itertuples(index=False):
            self.log_alert("high_demand", f"High demand in {row.area_name} at {row.hour_bucket}", "HIGH")
        return high

    def anomaly_detection(self, current: pd.DataFrame, historical: pd.DataFrame) -> pd.DataFrame:
        baseline = historical.groupby("area_name")["orders_count"].agg(["mean", "std"]).reset_index()
        merged = current.merge(baseline, on="area_name", how="left")
        merged["z_score"] = (merged["orders_count"] - merged["mean"]) / merged["std"].replace(0, 1)
        threshold = ALERT_THRESHOLDS["anomaly_threshold"]
        anomalies = merged[merged["z_score"].abs() > threshold]
        for row in anomalies.itertuples(index=False):
            self.log_alert("anomaly", f"Demand anomaly in {row.area_name} z={row.z_score:.2f}", "CRITICAL")
        return anomalies

    def driver_assignment_alert(self, orders: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
        demand = orders.groupby("area_name")["order_id"].count().reset_index(name="orders")
        supply = drivers.groupby("primary_area")["driver_id"].count().reset_index(name="drivers")
        merged = demand.merge(supply, left_on="area_name", right_on="primary_area", how="left").fillna({"drivers": 0})
        merged["orders_per_driver"] = merged["orders"] / merged["drivers"].replace(0, 1)
        shortages = merged[merged["orders_per_driver"] > 8]
        for row in shortages.itertuples(index=False):
            self.log_alert("driver_shortage", f"Driver shortage in {row.area_name}", "MEDIUM")
        return shortages

    def delivery_delay_alert(self, active_deliveries: pd.DataFrame) -> pd.DataFrame:
        delayed = active_deliveries[active_deliveries["duration_minutes"] > ALERT_THRESHOLDS["delay_minutes_warning"]]
        for row in delayed.head(100).itertuples(index=False):
            self.log_alert("delivery_delay", f"Delivery {row.delivery_id} delayed", "HIGH")
        return delayed

    def save(self) -> None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8") as handle:
            for item in self.alerts:
                handle.write(json.dumps(item) + "\n")


def main() -> None:
    features = pd.read_csv(DATA_PATHS["processed"] / "demand_features.csv", parse_dates=["hour_bucket"])
    predictions = pd.read_csv(DATA_PATHS["exports"] / "predictions.csv", parse_dates=["hour_bucket"])
    deliveries = pd.read_csv(DATA_PATHS["processed"] / "deliveries_clean.csv")
    orders = pd.read_csv(DATA_PATHS["processed"] / "orders_clean.csv")
    drivers = pd.read_csv(DATA_PATHS["processed"] / "drivers_clean.csv")

    alert_system = AlertSystem()
    high_demand = alert_system.high_demand_alert(predictions, ALERT_THRESHOLDS["demand_alert_level"] / 2)
    anomalies = alert_system.anomaly_detection(features.tail(3000), features.iloc[:-3000] if len(features) > 3000 else features)
    shortages = alert_system.driver_assignment_alert(orders, drivers)
    delays = alert_system.delivery_delay_alert(deliveries)
    alert_system.save()

    high_demand.to_csv(DATA_PATHS["exports"] / "demand_alerts.csv", index=False)
    anomalies.to_csv(DATA_PATHS["exports"] / "demand_anomalies.csv", index=False)
    shortages.to_csv(DATA_PATHS["exports"] / "driver_assignments.csv", index=False)
    summary = {
        "total_alerts": len(alert_system.alerts),
        "high_demand_count": len(high_demand),
        "anomaly_count": len(anomalies),
        "driver_shortages": len(shortages),
        "delivery_delays": len(delays),
    }
    (DATA_PATHS["exports"] / "automation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Automation alerts generated.")


if __name__ == "__main__":
    main()
