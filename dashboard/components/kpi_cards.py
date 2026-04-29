"""Reusable KPI card rendering."""

from __future__ import annotations

import streamlit as st


def render_kpis(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (title, value) in zip(cols, items):
        col.metric(title, value)
