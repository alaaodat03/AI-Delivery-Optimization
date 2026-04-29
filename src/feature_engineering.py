"""Feature engineering pipeline for demand prediction."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import AREA_CENTROIDS, CITY_CONFIG, DATA_PATHS, LOGGING_CONFIG, REPORTS_DIR, TIME_CONFIG

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


class FeatureEngineer:
    """Build model-ready features from cleaned datasets."""

    def __init__(self, processed_path: Path | None = None) -> None:
        self.processed_path = processed_path or DATA_PATHS["processed"]
        self.exports_path = DATA_PATHS["exports"]
        self.orders: pd.DataFrame | None = None
        self.weather: pd.DataFrame | None = None
        self.hourly: pd.DataFrame | None = None
        self.feature_frame: pd.DataFrame | None = None

    def load_data(self) -> None:
        """Load cleaned order and weather data."""
        self.orders = pd.read_csv(self.processed_path / "orders_clean.csv", parse_dates=["order_timestamp"])
        self.weather = pd.read_csv(self.processed_path / "weather_clean.csv", parse_dates=["timestamp"])
        LOGGER.info("Loaded orders and weather data for feature engineering.")

    def build_hourly_area_frame(self) -> pd.DataFrame:
        """Aggregate to hourly x area demand grain."""
        if self.orders is None:
            raise ValueError("Orders data is not loaded.")

        frame = self.orders.copy()
        frame["hour_bucket"] = frame["order_timestamp"].dt.floor("h")
        hourly = (
            frame.groupby(["hour_bucket", "area_name"], as_index=False)
            .agg(
                orders_count=("order_id", "count"),
                avg_order_value=("order_value", "mean"),
                avg_items_count=("items_count", "mean"),
                avg_distance_km=("distance_km", "mean"),
            )
            .sort_values(["area_name", "hour_bucket"])
        )

        all_hours = pd.date_range(hourly["hour_bucket"].min(), hourly["hour_bucket"].max(), freq="h")
        all_areas = sorted(frame["area_name"].dropna().unique())
        full_grid = pd.MultiIndex.from_product([all_hours, all_areas], names=["hour_bucket", "area_name"])
        hourly = hourly.set_index(["hour_bucket", "area_name"]).reindex(full_grid, fill_value=0).reset_index()
        self.hourly = hourly
        LOGGER.info("Built hourly-area frame with %s rows.", len(hourly))
        return hourly

    def add_time_features(self) -> None:
        """Create time and cyclical features."""
        if self.hourly is None:
            raise ValueError("Hourly data is not prepared.")

        df = self.hourly
        ts = df["hour_bucket"]
        df["hour"] = ts.dt.hour
        df["day_of_week"] = ts.dt.dayofweek
        df["day_of_month"] = ts.dt.day
        df["month"] = ts.dt.month
        df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
        df["is_weekend"] = df["day_of_week"].isin(TIME_CONFIG["weekend_days"]).astype(int)

        peak_hours = set(TIME_CONFIG["peak_hours"]["lunch"] + TIME_CONFIG["peak_hours"]["dinner"])
        df["is_peak_hour"] = df["hour"].isin(peak_hours).astype(int)

        holidays = {pd.Timestamp(value).date() for value in TIME_CONFIG["holidays"]}
        df["is_holiday"] = ts.dt.date.isin(holidays).astype(int)

        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        self.hourly = df

    def add_lag_features(self) -> None:
        """Create lag and rolling-window demand features."""
        if self.hourly is None:
            raise ValueError("Hourly data is not prepared.")
        df = self.hourly.sort_values(["area_name", "hour_bucket"]).copy()
        grouped = df.groupby("area_name")["orders_count"]

        df["orders_1h_ago"] = grouped.shift(1).fillna(0)
        df["orders_24h_ago"] = grouped.shift(24).fillna(0)
        df["orders_168h_ago"] = grouped.shift(168).fillna(0)
        df["rolling_mean_3h"] = (
            grouped.shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0)
        )
        df["rolling_mean_24h"] = (
            grouped.shift(1).rolling(24, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0)
        )
        df["rolling_std_24h"] = (
            grouped.shift(1).rolling(24, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
        )
        for col in ["rolling_mean_3h", "rolling_mean_24h", "rolling_std_24h"]:
            df[col] = df[col].fillna(0)
        self.hourly = df

    def add_weather_features(self) -> None:
        """Join weather and derive weather indicators."""
        if self.hourly is None or self.weather is None:
            raise ValueError("Required frames are missing.")

        weather = self.weather.copy()
        weather["hour_bucket"] = weather["timestamp"].dt.floor("h")
        weather = weather.drop(columns=["timestamp"]).drop_duplicates(subset=["hour_bucket"])

        df = self.hourly.merge(weather, on="hour_bucket", how="left")
        df["weather_condition"] = df["weather_condition"].fillna("clear")
        weather_map = {"clear": 0, "cloudy": 1, "rain": 2, "storm": 3}
        df["weather_condition_encoded"] = df["weather_condition"].map(weather_map).fillna(0).astype(int)
        df["is_rainy"] = df["weather_condition"].isin(["rain", "storm"]).astype(int)
        df["is_extreme_weather"] = ((df["weather_condition"] == "storm") | (df["temperature_c"] > 38)).astype(int)
        self.hourly = df

    def add_geographic_features(self) -> None:
        """Add area encoding, distance to center, and area demand means."""
        if self.hourly is None:
            raise ValueError("Hourly data is not prepared.")

        df = self.hourly.copy()
        area_mean_target = df.groupby("area_name")["orders_count"].mean()
        df["area_encoded"] = df["area_name"].map(area_mean_target).astype(float)

        city_lat = CITY_CONFIG["center_lat"]
        city_lng = CITY_CONFIG["center_lng"]

        def area_distance(area: str) -> float:
            lat, lng = AREA_CENTROIDS.get(area, (city_lat, city_lng))
            return float(np.sqrt((lat - city_lat) ** 2 + (lng - city_lng) ** 2))

        df["distance_to_center"] = df["area_name"].map(area_distance)
        df["area_avg_demand"] = df["area_name"].map(area_mean_target).astype(float)
        self.hourly = df

    def add_interaction_features(self) -> None:
        """Create interaction features useful for non-linear models."""
        if self.hourly is None:
            raise ValueError("Hourly data is not prepared.")
        df = self.hourly
        df["weekend_x_peak_hour"] = df["is_weekend"] * df["is_peak_hour"]
        df["rain_x_dinner_time"] = df["is_rainy"] * df["hour"].isin(TIME_CONFIG["peak_hours"]["dinner"]).astype(int)
        self.hourly = df

    def save_features(self) -> Path:
        """Save engineered features to processed and exports folders."""
        if self.hourly is None:
            raise ValueError("No engineered features to save.")
        self.feature_frame = self.hourly.sort_values(["hour_bucket", "area_name"]).reset_index(drop=True)
        output_path = self.processed_path / "demand_features.csv"
        self.feature_frame.to_csv(output_path, index=False)
        self.exports_path.mkdir(parents=True, exist_ok=True)
        self.feature_frame.to_csv(self.exports_path / "demand_features_export.csv", index=False)
        LOGGER.info("Saved engineered features to %s", output_path)
        return output_path

    def generate_feature_importance_doc(self) -> Path:
        """Generate lightweight feature ranking documentation by correlation."""
        if self.feature_frame is None:
            raise ValueError("Feature frame is unavailable.")
        numeric = self.feature_frame.select_dtypes(include=[np.number]).copy()
        corr = numeric.corr(numeric_only=True)["orders_count"].drop(labels=["orders_count"], errors="ignore")
        ranking = corr.abs().sort_values(ascending=False).head(20)
        report_path = REPORTS_DIR / "feature_importance.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Feature Importance (Correlation Proxy)",
            "",
            "This initial ranking uses absolute Pearson correlation with `orders_count`.",
            "",
        ]
        for feature, value in ranking.items():
            lines.append(f"- `{feature}`: {value:.4f}")
        report_path.write_text("\n".join(lines), encoding="utf-8")
        LOGGER.info("Feature importance documentation saved to %s", report_path)
        return report_path

    def run(self) -> dict[str, Any]:
        """Execute full feature engineering pipeline."""
        self.load_data()
        self.build_hourly_area_frame()
        self.add_time_features()
        self.add_lag_features()
        self.add_weather_features()
        self.add_geographic_features()
        self.add_interaction_features()
        feature_path = self.save_features()
        importance_path = self.generate_feature_importance_doc()
        return {"features_path": feature_path, "importance_path": importance_path}


def main() -> None:
    """CLI entrypoint."""
    engineer = FeatureEngineer()
    results = engineer.run()
    LOGGER.info("Feature engineering completed: %s | %s", results["features_path"], results["importance_path"])


if __name__ == "__main__":
    main()
