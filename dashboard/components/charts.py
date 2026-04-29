"""Common chart factories."""

from __future__ import annotations

import pandas as pd
import plotly.express as px


def line_chart(df: pd.DataFrame, x: str, y: str, color: str | None = None, title: str = ""):
    return px.line(df, x=x, y=y, color=color, title=title, template="plotly_dark")
