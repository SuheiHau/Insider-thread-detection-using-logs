"""Cleaning and time-feature enrichment for CERT event logs."""
from __future__ import annotations

import pandas as pd

from src.config import settings


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add day, hour, dayofweek, is_weekend, is_afterhours columns.

    Operates in place via assignment; returns the same DataFrame for chaining.
    """
    ts = df["date"]
    df = df.assign(
        day=ts.dt.normalize(),
        hour=ts.dt.hour,
        dayofweek=ts.dt.dayofweek,
        is_weekend=ts.dt.dayofweek.isin(settings.WEEKEND_DAYS),
        is_afterhours=(ts.dt.hour < settings.OFFICE_START_HOUR)
        | (ts.dt.hour >= settings.OFFICE_END_HOUR)
        | ts.dt.dayofweek.isin(settings.WEEKEND_DAYS),
    )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop malformed rows (missing user/date) and attach time features."""
    df = df.dropna(subset=["date", "user"]).copy()
    df = add_time_features(df)
    return df
