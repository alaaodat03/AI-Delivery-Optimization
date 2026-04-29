"""Demand model tests."""

import pandas as pd

from src.demand_model import main as demand_model_main


def test_demand_model_output_exists() -> None:
    demand_model_main()
    predictions = pd.read_csv("data/exports/predictions.csv")
    assert len(predictions) > 0
    assert "predicted_orders" in predictions.columns
    assert (predictions["predicted_orders"] >= 0).all()
