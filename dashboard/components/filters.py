"""Shared filter controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def date_filter(df: pd.DataFrame, col: str) -> pd.DataFrame:
    start = pd.to_datetime(df[col]).min().date()
    end = pd.to_datetime(df[col]).max().date()
    date_range = st.date_input("Date range", (start, end))
    if isinstance(date_range, tuple) and len(date_range) == 2:
        return df[(pd.to_datetime(df[col]).dt.date >= date_range[0]) & (pd.to_datetime(df[col]).dt.date <= date_range[1])]
    return df
