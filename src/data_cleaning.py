"""Data cleaning module with quality checks and reporting."""

from __future__ import annotations

import logging
import logging.config
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import CITY_CONFIG, DATA_PATHS, LOGGING_CONFIG, REPORTS_DIR

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


@dataclass
class QualitySnapshot:
    """Keep before/after data quality metrics for one dataset."""

    dataset: str
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int
    duplicates_removed: int
    outliers_removed: int


class DataCleaner:
    """Production-style cleaner for simulated delivery platform datasets."""

    def __init__(self, raw_path: Path | None = None, processed_path: Path | None = None) -> None:
        self.raw_path = raw_path or DATA_PATHS["raw"]
        self.processed_path = processed_path or DATA_PATHS["processed"]
        self.datasets: dict[str, pd.DataFrame] = {}
        self.snapshots: list[QualitySnapshot] = []
        self._outlier_removed: dict[str, int] = {}

    def load_raw_data(self) -> dict[str, pd.DataFrame]:
        """Load raw CSV files from `data/raw`."""
        try:
            self.datasets["restaurants"] = pd.read_csv(self.raw_path / "restaurants.csv")
            self.datasets["drivers"] = pd.read_csv(self.raw_path / "drivers.csv")
            self.datasets["weather"] = pd.read_csv(self.raw_path / "weather.csv")
            self.datasets["orders"] = pd.read_csv(self.raw_path / "orders.csv")
            self.datasets["deliveries"] = pd.read_csv(self.raw_path / "deliveries.csv")
            LOGGER.info("Loaded raw datasets from %s", self.raw_path)
            return self.datasets
        except Exception as exc:
            LOGGER.exception("Failed loading raw data: %s", exc)
            raise

    def handle_missing_values(self) -> None:
        """Fill missing values using column-type-aware strategies."""
        for name, df in self.datasets.items():
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            object_cols = df.select_dtypes(include=["object", "string"]).columns
            bool_cols = df.select_dtypes(include=["bool"]).columns

            for col in numeric_cols:
                if df[col].isna().any():
                    df[col] = df[col].fillna(df[col].median())
            for col in object_cols:
                if df[col].isna().any():
                    df[col] = df[col].fillna("unknown")
            for col in bool_cols:
                if df[col].isna().any():
                    df[col] = df[col].fillna(False)

            self.datasets[name] = df
        LOGGER.info("Missing values handled for all datasets.")

    def remove_duplicates(self) -> None:
        """Remove duplicated records and log counts."""
        unique_keys = {
            "restaurants": ["restaurant_id"],
            "drivers": ["driver_id"],
            "weather": ["timestamp"],
            "orders": ["order_id"],
            "deliveries": ["delivery_id"],
        }
        for name, df in self.datasets.items():
            before = len(df)
            subset = unique_keys.get(name)
            df = df.drop_duplicates(subset=subset)
            removed = before - len(df)
            if removed > 0:
                LOGGER.warning("Removed %s duplicate rows from %s.", removed, name)
            self.datasets[name] = df

    def validate_coordinates(self) -> None:
        """Keep records with coordinates inside Amman boundaries."""
        lat_min, lat_max = CITY_CONFIG["lat_bounds"]
        lng_min, lng_max = CITY_CONFIG["lng_bounds"]

        if "restaurants" in self.datasets:
            df = self.datasets["restaurants"]
            self.datasets["restaurants"] = df[
                df["lat"].between(lat_min, lat_max) & df["lng"].between(lng_min, lng_max)
            ]

        if "orders" in self.datasets:
            df = self.datasets["orders"]
            mask = (
                df["pickup_lat"].between(lat_min, lat_max)
                & df["pickup_lng"].between(lng_min, lng_max)
                & df["dropoff_lat"].between(lat_min, lat_max)
                & df["dropoff_lng"].between(lng_min, lng_max)
            )
            self.datasets["orders"] = df[mask]
        LOGGER.info("Coordinate validation complete.")

    def validate_timestamps(self) -> None:
        """Validate logical ordering for time columns."""
        orders = self.datasets.get("orders")
        deliveries = self.datasets.get("deliveries")
        weather = self.datasets.get("weather")

        if orders is not None:
            orders["order_timestamp"] = pd.to_datetime(orders["order_timestamp"], errors="coerce")
            self.datasets["orders"] = orders.dropna(subset=["order_timestamp"])

        if weather is not None:
            weather["timestamp"] = pd.to_datetime(weather["timestamp"], errors="coerce")
            self.datasets["weather"] = weather.dropna(subset=["timestamp"])

        if deliveries is not None:
            deliveries["pickup_time"] = pd.to_datetime(deliveries["pickup_time"], errors="coerce")
            deliveries["dropoff_time"] = pd.to_datetime(deliveries["dropoff_time"], errors="coerce")
            deliveries = deliveries.dropna(subset=["pickup_time", "dropoff_time"])
            deliveries = deliveries[deliveries["pickup_time"] <= deliveries["dropoff_time"]]
            self.datasets["deliveries"] = deliveries
        LOGGER.info("Timestamp validation complete.")

    def handle_outliers(self) -> None:
        """Filter numeric outliers using IQR rule."""
        target_columns = {
            "orders": ["order_value", "distance_km", "items_count"],
            "deliveries": ["distance_km", "duration_minutes", "tip_amount"],
            "weather": ["temperature_c", "humidity", "precipitation_mm", "wind_speed_kmh"],
            "drivers": ["rating", "experience_months"],
            "restaurants": ["avg_rating"],
        }
        self._outlier_removed = {}
        for name, columns in target_columns.items():
            df = self.datasets.get(name)
            if df is None or df.empty:
                continue
            before = len(df)
            for col in columns:
                if col not in df.columns:
                    continue
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - (1.5 * iqr)
                upper = q3 + (1.5 * iqr)
                df = df[df[col].between(lower, upper)]
            self.datasets[name] = df
            self._outlier_removed[name] = before - len(df)
        LOGGER.info("Outlier handling complete.")

    def fix_data_types(self) -> None:
        """Set datetime and category dtypes explicitly."""
        if "orders" in self.datasets:
            orders = self.datasets["orders"]
            orders["order_timestamp"] = pd.to_datetime(orders["order_timestamp"], errors="coerce")
            for col in ["area_name", "payment_method", "order_status"]:
                if col in orders.columns:
                    orders[col] = orders[col].astype("category")
            self.datasets["orders"] = orders

        if "deliveries" in self.datasets:
            deliveries = self.datasets["deliveries"]
            deliveries["pickup_time"] = pd.to_datetime(deliveries["pickup_time"], errors="coerce")
            deliveries["dropoff_time"] = pd.to_datetime(deliveries["dropoff_time"], errors="coerce")
            if "delivery_status" in deliveries.columns:
                deliveries["delivery_status"] = deliveries["delivery_status"].astype("category")
            self.datasets["deliveries"] = deliveries

        if "restaurants" in self.datasets:
            restaurants = self.datasets["restaurants"]
            for col in ["cuisine_type", "area", "price_range"]:
                if col in restaurants.columns:
                    restaurants[col] = restaurants[col].astype("category")
            self.datasets["restaurants"] = restaurants

        if "drivers" in self.datasets:
            drivers = self.datasets["drivers"]
            for col in ["vehicle_type", "primary_area"]:
                if col in drivers.columns:
                    drivers[col] = drivers[col].astype("category")
            drivers["hire_date"] = pd.to_datetime(drivers["hire_date"], errors="coerce")
            self.datasets["drivers"] = drivers
        LOGGER.info("Data type fixes complete.")

    def merge_datasets(self) -> pd.DataFrame:
        """Create a unified analytical dataset for downstream modules."""
        orders = self.datasets["orders"]
        restaurants = self.datasets["restaurants"]
        deliveries = self.datasets["deliveries"]
        drivers = self.datasets["drivers"]
        weather = self.datasets["weather"]

        weather_hourly = weather.copy()
        weather_hourly["timestamp_hour"] = weather_hourly["timestamp"].dt.floor("h")

        merged = orders.merge(
            restaurants[["restaurant_id", "cuisine_type", "area", "avg_rating", "price_range"]],
            on="restaurant_id",
            how="left",
        )
        merged = merged.merge(
            deliveries[
                [
                    "order_id",
                    "driver_id",
                    "pickup_time",
                    "dropoff_time",
                    "duration_minutes",
                    "customer_rating",
                    "tip_amount",
                ]
            ],
            on="order_id",
            how="left",
        )
        merged = merged.merge(
            drivers[["driver_id", "vehicle_type", "rating", "experience_months", "primary_area"]],
            on="driver_id",
            how="left",
        )
        merged["timestamp_hour"] = merged["order_timestamp"].dt.floor("h")
        merged = merged.merge(
            weather_hourly[
                [
                    "timestamp_hour",
                    "temperature_c",
                    "humidity",
                    "precipitation_mm",
                    "weather_condition",
                    "wind_speed_kmh",
                ]
            ],
            on="timestamp_hour",
            how="left",
        )
        merged = merged.drop(columns=["timestamp_hour"])
        self.datasets["analytical_view"] = merged
        LOGGER.info("Unified analytical dataset built with %s rows.", len(merged))
        return merged

    def save_processed_data(self) -> None:
        """Persist cleaned data to `data/processed`."""
        self.processed_path.mkdir(parents=True, exist_ok=True)
        mapping = {
            "restaurants": "restaurants_clean.csv",
            "drivers": "drivers_clean.csv",
            "weather": "weather_clean.csv",
            "orders": "orders_clean.csv",
            "deliveries": "deliveries_clean.csv",
            "analytical_view": "analytical_view.csv",
        }
        for key, filename in mapping.items():
            frame = self.datasets.get(key)
            if frame is not None:
                frame.to_csv(self.processed_path / filename, index=False)
        LOGGER.info("Processed datasets saved to %s", self.processed_path)

    def generate_data_quality_report(self, report_path: Path | None = None) -> Path:
        """Generate HTML report with before/after quality snapshots."""
        report_path = report_path or (REPORTS_DIR / "data_quality_report.html")
        quality_rows = []
        for name, df in self.datasets.items():
            if name == "analytical_view":
                continue
            quality_rows.append(
                {
                    "dataset": name,
                    "rows_after": len(df),
                    "missing_after": int(df.isna().sum().sum()),
                    "outliers_removed": self._outlier_removed.get(name, 0),
                }
            )
        quality_df = pd.DataFrame(quality_rows).sort_values("dataset")
        html = f"""
        <html>
        <head>
            <title>Data Quality Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 24px; }}
                h1 {{ color: #1f3b70; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
                th {{ background-color: #f3f6fb; }}
            </style>
        </head>
        <body>
            <h1>Data Quality Report</h1>
            <p>Generated by <strong>DataCleaner</strong>.</p>
            {quality_df.to_html(index=False)}
        </body>
        </html>
        """
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(html, encoding="utf-8")
        LOGGER.info("Data quality report written to %s", report_path)
        return report_path

    def run(self) -> dict[str, Any]:
        """Execute the full cleaning pipeline in required order."""
        self.load_raw_data()
        self.handle_missing_values()
        self.remove_duplicates()
        self.validate_coordinates()
        self.validate_timestamps()
        self.handle_outliers()
        self.fix_data_types()
        analytical_view = self.merge_datasets()
        self.save_processed_data()
        report_path = self.generate_data_quality_report()
        return {"analytical_view": analytical_view, "report_path": report_path}


def main() -> None:
    """CLI entrypoint for cleaning module."""
    cleaner = DataCleaner()
    try:
        results = cleaner.run()
        LOGGER.info("Data cleaning pipeline completed. Analytical rows: %s", len(results["analytical_view"]))
    except Exception as exc:
        LOGGER.exception("Data cleaning failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
