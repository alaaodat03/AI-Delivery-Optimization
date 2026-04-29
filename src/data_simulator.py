"""Synthetic data simulator for the Amman delivery optimization project."""

from __future__ import annotations

import argparse
import logging
import logging.config
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    AREA_CENTROIDS,
    AREAS,
    CITY_CONFIG,
    CUISINE_TYPES,
    DATA_PATHS,
    LOGGING_CONFIG,
    RANDOM_SEED,
    TIME_CONFIG,
    VEHICLE_TYPES,
)

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)

FIRST_NAMES = [
    "Ahmad",
    "Mohammad",
    "Sami",
    "Omar",
    "Yousef",
    "Hassan",
    "Tariq",
    "Khaled",
    "Mahmoud",
    "Zaid",
    "Alaa",
    "Ayman",
]
LAST_NAMES = [
    "Al-Khatib",
    "Haddad",
    "Nasser",
    "Qudah",
    "Masri",
    "Abu-Rumman",
    "Kanaan",
    "Sawalha",
    "Shawabkeh",
    "Bani-Hani",
]
PAYMENT_METHODS = ["cash", "card", "wallet"]
ORDER_STATUSES = ["delivered", "cancelled", "failed"]
WEATHER_CONDITIONS = ["clear", "cloudy", "rain", "storm"]


@dataclass
class SimulationOutput:
    """Container for all generated simulation datasets."""

    restaurants: pd.DataFrame
    drivers: pd.DataFrame
    weather: pd.DataFrame
    orders: pd.DataFrame
    deliveries: pd.DataFrame


def haversine_distance(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute haversine distance in kilometers between two coordinates."""
    radius_km = 6371.0
    lat1_rad, lat2_rad = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlng / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


@lru_cache(maxsize=1)
def area_probabilities() -> tuple[np.ndarray, np.ndarray]:
    """Return ordered area list and probability vector."""
    hot_areas = {"Abdoun", "Sweifieh"}
    raw_weights = []
    for area in AREAS:
        weight = 2.6 if area in hot_areas else 1.0
        raw_weights.append(weight)
    probs = np.array(raw_weights, dtype=float)
    probs = probs / probs.sum()
    return np.array(AREAS), probs


class DeliveryDataSimulator:
    """Generate production-style synthetic delivery platform datasets."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.lat_bounds = CITY_CONFIG["lat_bounds"]
        self.lng_bounds = CITY_CONFIG["lng_bounds"]
        self.ramadan_start = pd.Timestamp(TIME_CONFIG["ramadan_start"])
        self.ramadan_end = pd.Timestamp(TIME_CONFIG["ramadan_end"])

    def generate_restaurants(self, n_records: int = 500) -> pd.DataFrame:
        """Generate restaurants dataset."""
        area_names, area_probs = area_probabilities()
        areas = self.rng.choice(area_names, size=n_records, p=area_probs)
        cuisines = self.rng.choice(CUISINE_TYPES, size=n_records)
        ratings = np.clip(self.rng.normal(loc=4.2, scale=0.45, size=n_records), 2.6, 5.0)
        price_levels = self.rng.choice(["$", "$$", "$$$"], size=n_records, p=[0.35, 0.5, 0.15])
        opens_at = self.rng.choice(["09:00", "10:00", "11:00"], size=n_records, p=[0.25, 0.45, 0.30])
        closes_at = self.rng.choice(["23:00", "00:00", "01:00"], size=n_records, p=[0.4, 0.4, 0.2])

        latitudes: list[float] = []
        longitudes: list[float] = []
        for area in areas:
            center_lat, center_lng = AREA_CENTROIDS[area]
            lat = np.clip(center_lat + self.rng.normal(0, 0.01), *self.lat_bounds)
            lng = np.clip(center_lng + self.rng.normal(0, 0.01), *self.lng_bounds)
            latitudes.append(float(lat))
            longitudes.append(float(lng))

        restaurants = pd.DataFrame(
            {
                "restaurant_id": [f"REST_{index:04d}" for index in range(1, n_records + 1)],
                "name": [f"{cuisine} Kitchen {index}" for index, cuisine in enumerate(cuisines, start=1)],
                "cuisine_type": cuisines,
                "area": areas,
                "lat": np.round(latitudes, 6),
                "lng": np.round(longitudes, 6),
                "avg_rating": np.round(ratings, 2),
                "price_range": price_levels,
                "opens_at": opens_at,
                "closes_at": closes_at,
            }
        )
        return restaurants

    def generate_drivers(self, n_records: int = 200) -> pd.DataFrame:
        """Generate drivers dataset."""
        area_names, area_probs = area_probabilities()
        primary_areas = self.rng.choice(area_names, size=n_records, p=area_probs)
        vehicle_types = self.rng.choice(VEHICLE_TYPES, size=n_records, p=[0.28, 0.37, 0.35])
        ratings = np.clip(self.rng.normal(4.4, 0.35, n_records), 3.0, 5.0)
        experience_months = self.rng.integers(1, 72, size=n_records)
        active_status = self.rng.choice([True, False], size=n_records, p=[0.9, 0.1])
        hire_dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(
            self.rng.integers(0, 2200, size=n_records), unit="D"
        )

        driver_names = [
            f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}" for _ in range(n_records)
        ]

        drivers = pd.DataFrame(
            {
                "driver_id": [f"DRV_{index:04d}" for index in range(1, n_records + 1)],
                "driver_name": driver_names,
                "vehicle_type": vehicle_types,
                "rating": np.round(ratings, 2),
                "experience_months": experience_months,
                "active_status": active_status,
                "hire_date": hire_dates,
                "primary_area": primary_areas,
            }
        )
        return drivers

    def generate_weather(self, start: str, end: str) -> pd.DataFrame:
        """Generate hourly weather data for the configured period."""
        timestamps = pd.date_range(start=start, end=end, freq="h", inclusive="left")
        day_of_year = timestamps.dayofyear.to_numpy()
        month = timestamps.month.to_numpy()
        n_rows = len(timestamps)

        # Seasonal Jordan pattern with warm summer and cool winter.
        seasonal_temp = 21 + 12 * np.sin(2 * np.pi * (day_of_year - 170) / 365)
        daily_temp_pattern = 4 * np.sin(2 * np.pi * (timestamps.hour.to_numpy() - 14) / 24)
        noise = self.rng.normal(0, 1.8, n_rows)
        temperature_c = seasonal_temp + daily_temp_pattern + noise
        temperature_c = np.where(np.isin(month, [12, 1, 2]), np.clip(temperature_c, 5, 15), temperature_c)
        temperature_c = np.where(np.isin(month, [6, 7, 8]), np.clip(temperature_c, 30, 40), temperature_c)

        rain_prob = np.where(np.isin(month, [12, 1, 2]), 0.22, 0.05)
        rain_events = self.rng.random(n_rows) < rain_prob
        storm_events = (self.rng.random(n_rows) < np.where(np.isin(month, [12, 1, 2]), 0.035, 0.01)) & rain_events
        precipitation_mm = np.where(rain_events, self.rng.gamma(shape=2.0, scale=1.4, size=n_rows), 0.0)
        precipitation_mm = np.where(storm_events, precipitation_mm * 1.8, precipitation_mm)

        humidity = np.clip(self.rng.normal(loc=55, scale=17, size=n_rows), 15, 98)
        wind_speed_kmh = np.clip(self.rng.normal(loc=13, scale=5, size=n_rows), 1, 45)
        wind_speed_kmh = np.where(storm_events, wind_speed_kmh * 1.5, wind_speed_kmh)

        condition = np.full(n_rows, "clear", dtype=object)
        condition[(humidity > 70) & (~rain_events)] = "cloudy"
        condition[rain_events] = "rain"
        condition[storm_events] = "storm"

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "temperature_c": np.round(temperature_c, 2),
                "humidity": np.round(humidity, 2),
                "precipitation_mm": np.round(precipitation_mm, 2),
                "weather_condition": condition,
                "wind_speed_kmh": np.round(wind_speed_kmh, 2),
            }
        )

    def _is_peak_hour(self, hour: int, timestamp: pd.Timestamp) -> bool:
        lunch_hours = set(TIME_CONFIG["peak_hours"]["lunch"])
        dinner_hours = set(TIME_CONFIG["peak_hours"]["dinner"])
        if self.ramadan_start <= timestamp <= self.ramadan_end:
            return hour in {18, 19, 20, 21, 22, 23}
        return hour in lunch_hours.union(dinner_hours)

    def _order_status(self, weather_condition: str) -> str:
        status = self.rng.choice(ORDER_STATUSES, p=[0.92, 0.05, 0.03])
        if weather_condition == "storm":
            return self.rng.choice(ORDER_STATUSES, p=[0.86, 0.08, 0.06])
        return str(status)

    def generate_orders(
        self,
        restaurants: pd.DataFrame,
        drivers: pd.DataFrame,
        weather: pd.DataFrame,
        target_orders: int = 50_000,
    ) -> pd.DataFrame:
        """Generate order-level records with realistic time, area, and weather effects."""
        restaurants_by_area = {area: frame for area, frame in restaurants.groupby("area")}
        area_names, area_probs = area_probabilities()
        base_lambda = max(target_orders / len(weather), 1.0)

        orders: list[dict[str, Any]] = []
        order_counter = 1

        for weather_row in weather.itertuples(index=False):
            timestamp: pd.Timestamp = weather_row.timestamp
            is_weekend = timestamp.weekday() in TIME_CONFIG["weekend_days"]
            is_peak = self._is_peak_hour(timestamp.hour, timestamp)

            demand_factor = 0.55
            demand_factor += 2.25 if is_peak else 0.25
            demand_factor *= 1.60 if is_weekend else 1.0
            demand_factor *= 1.35 if weather_row.weather_condition == "rain" else 1.0
            demand_factor *= 0.80 if weather_row.weather_condition == "storm" else 1.0
            demand_factor *= 1.10 if self.ramadan_start <= timestamp <= self.ramadan_end and timestamp.hour >= 18 else 1.0

            orders_this_hour = int(self.rng.poisson(base_lambda * demand_factor))
            if orders_this_hour == 0:
                continue

            for _ in range(orders_this_hour):
                area_name = str(self.rng.choice(area_names, p=area_probs))
                selected_restaurants = restaurants_by_area.get(area_name, restaurants)
                restaurant = selected_restaurants.sample(
                    n=1, random_state=int(self.rng.integers(1, 1_000_000))
                ).iloc[0]

                center_lat, center_lng = AREA_CENTROIDS[area_name]
                pickup_lat = float(restaurant["lat"])
                pickup_lng = float(restaurant["lng"])
                dropoff_lat = float(np.clip(center_lat + self.rng.normal(0, 0.012), *self.lat_bounds))
                dropoff_lng = float(np.clip(center_lng + self.rng.normal(0, 0.012), *self.lng_bounds))
                distance_km = max(haversine_distance(pickup_lat, pickup_lng, dropoff_lat, dropoff_lng), 0.3)

                order_value = float(self.rng.lognormal(mean=2.75, sigma=0.42))
                items_count = int(np.clip(self.rng.poisson(2.6) + 1, 1, 10))
                payment_method = str(self.rng.choice(PAYMENT_METHODS, p=[0.22, 0.58, 0.20]))
                order_status = self._order_status(weather_row.weather_condition)
                minute_offset = int(self.rng.integers(0, 60))
                order_timestamp = timestamp + pd.Timedelta(minutes=minute_offset)

                orders.append(
                    {
                        "order_id": f"ORD_{order_counter:07d}",
                        "customer_id": f"CUS_{int(self.rng.integers(1, 18_000)):05d}",
                        "restaurant_id": restaurant["restaurant_id"],
                        "order_timestamp": order_timestamp,
                        "pickup_lat": round(pickup_lat, 6),
                        "pickup_lng": round(pickup_lng, 6),
                        "dropoff_lat": round(dropoff_lat, 6),
                        "dropoff_lng": round(dropoff_lng, 6),
                        "area_name": area_name,
                        "order_value": round(max(order_value, 3.5), 2),
                        "items_count": items_count,
                        "payment_method": payment_method,
                        "order_status": order_status,
                        "distance_km": round(distance_km, 3),
                    }
                )
                order_counter += 1

        orders_df = pd.DataFrame(orders)
        if len(orders_df) > target_orders * 1.1:
            orders_df = orders_df.sample(n=target_orders, random_state=self.seed).sort_values("order_timestamp")
        return orders_df.reset_index(drop=True)

    def generate_deliveries(
        self,
        orders: pd.DataFrame,
        drivers: pd.DataFrame,
        weather: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate deliveries linked to delivered orders only."""
        delivered_orders = orders[orders["order_status"] == "delivered"].copy()
        if delivered_orders.empty:
            return pd.DataFrame()

        weather_lookup = weather.set_index("timestamp").sort_index()
        active_drivers = drivers[drivers["active_status"]].copy()
        if active_drivers.empty:
            active_drivers = drivers.copy()

        delivery_rows: list[dict[str, Any]] = []
        driver_loads: dict[str, int] = {driver_id: 0 for driver_id in active_drivers["driver_id"]}

        for row in delivered_orders.itertuples(index=False):
            rounded_time = pd.Timestamp(row.order_timestamp).floor("h")
            weather_row = weather_lookup.reindex([rounded_time], method="nearest").iloc[0]

            lowest_load_driver = min(driver_loads, key=driver_loads.get)
            driver_loads[lowest_load_driver] += 1
            base_minutes = row.distance_km * 3.0

            peak_multiplier = 1.4 if self._is_peak_hour(pd.Timestamp(row.order_timestamp).hour, pd.Timestamp(row.order_timestamp)) else 1.0
            weather_multiplier = 1.2 if weather_row["weather_condition"] == "rain" else 1.0
            weather_multiplier *= 1.5 if weather_row["weather_condition"] == "storm" else 1.0
            random_noise = float(self.rng.normal(0, 4))
            duration_minutes = max(8.0, base_minutes * peak_multiplier * weather_multiplier + random_noise)

            pickup_delay = max(3.0, float(self.rng.normal(9, 3)))
            pickup_time = pd.Timestamp(row.order_timestamp) + pd.Timedelta(minutes=pickup_delay)
            dropoff_time = pickup_time + pd.Timedelta(minutes=duration_minutes)

            rating_center = 4.8 - min(duration_minutes / 60, 1.8)
            customer_rating = float(np.clip(self.rng.normal(rating_center, 0.35), 1.0, 5.0))
            tip_amount = float(np.clip(row.order_value * self.rng.normal(0.07, 0.03), 0.0, row.order_value * 0.25))

            delivery_rows.append(
                {
                    "delivery_id": f"DLV_{len(delivery_rows) + 1:07d}",
                    "order_id": row.order_id,
                    "driver_id": lowest_load_driver,
                    "pickup_time": pickup_time,
                    "dropoff_time": dropoff_time,
                    "distance_km": row.distance_km,
                    "duration_minutes": round(duration_minutes, 2),
                    "delivery_status": "completed",
                    "customer_rating": round(customer_rating, 2),
                    "tip_amount": round(tip_amount, 2),
                }
            )
        return pd.DataFrame(delivery_rows)

    def run(
        self,
        simulation_start: str | None = None,
        simulation_end: str | None = None,
        target_orders: int = 50_000,
    ) -> SimulationOutput:
        """Run all simulation steps and return generated datasets."""
        start = simulation_start or TIME_CONFIG["simulation_start"]
        end = simulation_end or TIME_CONFIG["simulation_end"]

        restaurants = self.generate_restaurants()
        drivers = self.generate_drivers()
        weather = self.generate_weather(start=start, end=end)
        orders = self.generate_orders(restaurants=restaurants, drivers=drivers, weather=weather, target_orders=target_orders)
        deliveries = self.generate_deliveries(orders=orders, drivers=drivers, weather=weather)
        return SimulationOutput(
            restaurants=restaurants,
            drivers=drivers,
            weather=weather,
            orders=orders,
            deliveries=deliveries,
        )


def save_simulation_data(output: SimulationOutput) -> None:
    """Persist generated dataframes to raw data directory."""
    raw_dir = DATA_PATHS["raw"]
    output.restaurants.to_csv(raw_dir / "restaurants.csv", index=False)
    output.drivers.to_csv(raw_dir / "drivers.csv", index=False)
    output.weather.to_csv(raw_dir / "weather.csv", index=False)
    output.orders.to_csv(raw_dir / "orders.csv", index=False)
    output.deliveries.to_csv(raw_dir / "deliveries.csv", index=False)


def summary_table(output: SimulationOutput) -> pd.DataFrame:
    """Build a concise summary table for generated datasets."""
    return pd.DataFrame(
        [
            {"dataset": "restaurants", "rows": len(output.restaurants), "columns": output.restaurants.shape[1]},
            {"dataset": "drivers", "rows": len(output.drivers), "columns": output.drivers.shape[1]},
            {"dataset": "weather", "rows": len(output.weather), "columns": output.weather.shape[1]},
            {"dataset": "orders", "rows": len(output.orders), "columns": output.orders.shape[1]},
            {"dataset": "deliveries", "rows": len(output.deliveries), "columns": output.deliveries.shape[1]},
        ]
    )


def run_and_save(target_orders: int = 50_000) -> SimulationOutput:
    """Generate all datasets and write CSV outputs with logging."""
    simulator = DeliveryDataSimulator(seed=RANDOM_SEED)
    try:
        LOGGER.info("Starting synthetic data generation for Amman.")
        output = simulator.run(target_orders=target_orders)
        save_simulation_data(output)
        LOGGER.info("Synthetic datasets saved to %s", DATA_PATHS["raw"])
        LOGGER.info("Generation summary:\n%s", summary_table(output).to_string(index=False))
        return output
    except Exception as exc:
        LOGGER.exception("Failed to generate simulation data: %s", exc)
        raise


def build_parser() -> argparse.ArgumentParser:
    """Create command-line parser for simulator module."""
    parser = argparse.ArgumentParser(description="Generate synthetic delivery platform data.")
    parser.add_argument("--target-orders", type=int, default=50_000, help="Approximate number of orders to generate.")
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    run_and_save(target_orders=args.target_orders)


if __name__ == "__main__":
    main()
