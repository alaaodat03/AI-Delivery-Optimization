"""Automated EDA report generation."""

from __future__ import annotations

import logging
import logging.config

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_PATHS, FIGURES_DIR, LOGGING_CONFIG, REPORTS_DIR

logging.config.dictConfig(LOGGING_CONFIG)
LOGGER = logging.getLogger(__name__)


def save_plot(fig: plt.Figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=120)
    plt.close(fig)


def main() -> None:
    orders = pd.read_csv(DATA_PATHS["processed"] / "orders_clean.csv", parse_dates=["order_timestamp"])
    features = pd.read_csv(DATA_PATHS["processed"] / "demand_features.csv", parse_dates=["hour_bucket"])
    drivers = pd.read_csv(DATA_PATHS["exports"] / "driver_scorecard.csv") if (DATA_PATHS["exports"] / "driver_scorecard.csv").exists() else pd.read_csv(DATA_PATHS["processed"] / "drivers_clean.csv")

    fig, ax = plt.subplots(figsize=(10, 4))
    orders["order_value"].hist(ax=ax, bins=40)
    ax.set_title("Order Value Distribution")
    save_plot(fig, "order_value_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    hourly = orders.assign(hour=orders["order_timestamp"].dt.hour).groupby("hour")["order_id"].count()
    hourly.plot(kind="bar", ax=ax)
    ax.set_title("Orders by Hour")
    save_plot(fig, "orders_by_hour.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = features.pivot_table(index="day_of_week", columns="hour", values="orders_count", aggfunc="mean")
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax)
    ax.set_title("Demand Heatmap Hour x Day")
    save_plot(fig, "demand_heatmap.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    corr = features.select_dtypes(include="number").corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix")
    save_plot(fig, "correlation_matrix.png")

    if "cluster" in drivers.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        drivers["cluster"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Driver Cluster Distribution")
        save_plot(fig, "driver_cluster_distribution.png")

    sample = orders.groupby("area_name", as_index=False).size().rename(columns={"size": "orders"})
    fmap = folium.Map(location=[31.95, 35.93], zoom_start=11)
    for row in sample.itertuples(index=False):
        sub = orders[orders["area_name"] == row.area_name]
        lat = sub["pickup_lat"].mean()
        lng = sub["pickup_lng"].mean()
        folium.CircleMarker(location=[lat, lng], radius=4 + row.orders / sample["orders"].max() * 10, popup=f"{row.area_name}: {row.orders}").add_to(fmap)
    fmap.save(str(FIGURES_DIR / "geographic_heatmap.html"))

    summary_html = REPORTS_DIR / "eda_summary.html"
    summary_html.write_text(
        "<html><body><h1>EDA Summary</h1><p>EDA artifacts generated in reports/figures.</p></body></html>",
        encoding="utf-8",
    )
    LOGGER.info("EDA report generated.")


if __name__ == "__main__":
    main()
