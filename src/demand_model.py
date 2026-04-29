"""Demand forecasting pipeline."""

from __future__ import annotations

import json
import logging
import logging.config
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from src.config import DATA_PATHS, LOGGING_CONFIG, MODEL_PATHS, MODELS_DIR, RANDOM_SEED

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)

TARGET = "orders_count"
CATEGORY_COLS = ["area_name"]
NUMERIC_COLS = [
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "is_weekend",
    "is_peak_hour",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "orders_1h_ago",
    "orders_24h_ago",
    "orders_168h_ago",
    "rolling_mean_3h",
    "rolling_mean_24h",
    "rolling_std_24h",
    "temperature_c",
    "humidity",
    "precipitation_mm",
    "wind_speed_kmh",
    "weather_condition_encoded",
    "is_rainy",
    "is_extreme_weather",
    "area_encoded",
    "distance_to_center",
    "area_avg_demand",
    "weekend_x_peak_hour",
    "rain_x_dinner_time",
]


def mape(y_true: pd.Series, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def build_pipeline(model: object) -> Pipeline:
    cat_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    num_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    preprocessor = ColumnTransformer(
        [
            ("cat", cat_pipeline, CATEGORY_COLS),
            ("num", num_pipeline, NUMERIC_COLS),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_models(features: pd.DataFrame) -> tuple[Pipeline, dict[str, object], pd.DataFrame]:
    features = features.sort_values("hour_bucket").reset_index(drop=True)
    split_idx = int(len(features) * 0.8)
    train_df = features.iloc[:split_idx].copy()
    test_df = features.iloc[split_idx:].copy()

    x_train = train_df[CATEGORY_COLS + NUMERIC_COLS]
    y_train = train_df[TARGET]
    x_test = test_df[CATEGORY_COLS + NUMERIC_COLS]
    y_test = test_df[TARGET]

    models: dict[str, object] = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }
    if HAS_XGBOOST:
        models["xgboost"] = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            tree_method="hist",
            n_jobs=-1,
        )

    metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}
    cv = TimeSeriesSplit(n_splits=3)

    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(x_train, y_train)
        pred = pipeline.predict(x_test)
        metric_row = evaluate(y_test, pred)
        cv_scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="r2")
        metric_row["cv_r2_mean"] = float(np.mean(cv_scores))
        metrics[name] = metric_row
        fitted[name] = pipeline
        LOGGER.info("%s metrics: %s", name, metric_row)

    winner_name = max(metrics, key=lambda k: metrics[k]["R2"])
    winner_pipe = fitted[winner_name]
    test_df["predicted_orders"] = np.clip(winner_pipe.predict(x_test), 0, None)
    test_df["abs_error"] = (test_df["predicted_orders"] - test_df[TARGET]).abs()

    return winner_pipe, {"winner": winner_name, "metrics": metrics}, test_df


def save_outputs(model: Pipeline, metrics: dict[str, object], predictions: pd.DataFrame) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATHS["demand_model"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATHS["demand_model"])
    MODEL_PATHS["demand_metrics"].write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    export_path = DATA_PATHS["exports"] / "predictions.csv"
    predictions.to_csv(export_path, index=False)
    predictions.to_csv(DATA_PATHS["exports"] / "predictions_vs_actual.csv", index=False)
    LOGGER.info("Saved model, metrics, and predictions.")


def main() -> None:
    features_path = DATA_PATHS["processed"] / "demand_features.csv"
    features = pd.read_csv(features_path, parse_dates=["hour_bucket"])
    model, metrics, test_df = train_models(features)
    save_outputs(model, metrics, test_df)


if __name__ == "__main__":
    main()
