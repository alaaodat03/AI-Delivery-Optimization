"""Feature engineering tests."""

import pandas as pd

from src.feature_engineering import main as fe_main


def test_feature_engineering_no_key_nulls() -> None:
    fe_main()
    df = pd.read_csv("data/processed/demand_features.csv")
    for col in ["orders_1h_ago", "orders_24h_ago", "orders_168h_ago"]:
        assert col in df.columns
        assert df[col].isna().sum() == 0
