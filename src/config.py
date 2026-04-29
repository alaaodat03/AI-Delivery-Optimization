"""Centralized configuration for the AI Delivery Optimization project."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATA_PATHS: dict[str, Path] = {
    "raw": DATA_DIR / "raw",
    "processed": DATA_DIR / "processed",
    "exports": DATA_DIR / "exports",
}
RAW_DIR = DATA_PATHS["raw"]
PROCESSED_DIR = DATA_PATHS["processed"]
EXPORTS_DIR = DATA_PATHS["exports"]

MODEL_PATHS: dict[str, Path] = {
    "demand_model": MODELS_DIR / "demand_model.joblib",
    "driver_clustering": MODELS_DIR / "driver_clustering.joblib",
    "demand_metrics": MODELS_DIR / "demand_metrics.json",
}

CITY_CONFIG: dict[str, Any] = {
    "name": "Amman",
    "country": "Jordan",
    "center_lat": 31.95,
    "center_lng": 35.93,
    "lat_bounds": (31.82, 32.08),
    "lng_bounds": (35.78, 36.05),
}

AREAS: list[str] = [
    "Abdoun",
    "Sweifieh",
    "Jabal Amman",
    "Khalda",
    "Tla'a Al-Ali",
    "Dabouq",
    "Shmeisani",
    "Jubeiha",
    "Marj Al-Hamam",
    "Al-Rabieh",
]

AREA_CENTROIDS: dict[str, tuple[float, float]] = {
    "Abdoun": (31.95, 35.89),
    "Sweifieh": (31.96, 35.86),
    "Jabal Amman": (31.95, 35.92),
    "Khalda": (32.01, 35.87),
    "Tla'a Al-Ali": (32.00, 35.88),
    "Dabouq": (32.04, 35.84),
    "Shmeisani": (31.97, 35.90),
    "Jubeiha": (32.03, 35.89),
    "Marj Al-Hamam": (31.88, 35.85),
    "Al-Rabieh": (31.99, 35.88),
}

CUISINE_TYPES: list[str] = ["Arabic", "Italian", "American", "Asian", "Indian", "Mexican"]
VEHICLE_TYPES: list[str] = ["bike", "car", "scooter"]

TIME_CONFIG: dict[str, Any] = {
    "simulation_start": os.getenv("SIMULATION_START", "2025-10-01"),
    "simulation_end": os.getenv("SIMULATION_END", "2026-04-01"),
    "peak_hours": {
        "lunch": [12, 13],
        "dinner": [19, 20, 21],
    },
    "weekend_days": [4, 5],  # Friday, Saturday
    "ramadan_start": os.getenv("RAMADAN_START", "2026-02-17"),
    "ramadan_end": os.getenv("RAMADAN_END", "2026-03-19"),
    "holidays": ["2025-12-25", "2026-01-01"],
}

ML_CONFIG: dict[str, Any] = {
    "random_state": int(os.getenv("RANDOM_STATE", "42")),
    "test_size": float(os.getenv("TEST_SIZE", "0.2")),
    "cv_folds": int(os.getenv("CV_FOLDS", "5")),
    "xgboost": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
    },
    "random_forest": {
        "n_estimators": 400,
        "max_depth": 18,
        "min_samples_leaf": 2,
    },
}

ALERT_THRESHOLDS: dict[str, float] = {
    "demand_alert_level": 1.35,
    "anomaly_threshold": 2.5,
    "delay_minutes_warning": 15.0,
    "driver_utilization_high": 0.90,
}

LOGGING_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {"format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s"},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "level": "INFO",
        }
    },
    "root": {"handlers": ["console"], "level": os.getenv("LOG_LEVEL", "INFO")},
}

RANDOM_SEED = ML_CONFIG["random_state"]


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for path in [*DATA_PATHS.values(), MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


ensure_directories()
