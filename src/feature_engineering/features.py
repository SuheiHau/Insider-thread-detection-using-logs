"""Behavioral / baseline-deviation features.

A user's own 30-day rolling mean is the personal baseline; today's value is
expressed as a z-score against that baseline. Far stronger signal than raw
counts because every employee has different normal volume.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import settings

_BASELINE_FEATURES = [
    "logon_count",
    "usb_insertions",
    "file_access_count",
    "emails_sent",
]


def compute_baseline_features(
    daily_profiles_df: pd.DataFrame,
    window_days: int | None = None,
) -> pd.DataFrame:
    """Add z-score columns relative to each user's trailing 30-day window.

    For the first window_days of a user, the rolling mean/std use whatever data
    is available (min_periods=1) — no NaNs left over.
    """
    window = window_days or settings.ROLLING_WINDOW_DAYS
    df = daily_profiles_df.sort_values(["user", "day"]).copy()

    rename_map = {
        "logon_count": "logon_count_deviation",
        "usb_insertions": "usb_insertions_deviation",
        "file_access_count": "file_access_deviation",
        "emails_sent": "email_count_deviation",
    }

    grouped = df.groupby("user", sort=False)
    for col in _BASELINE_FEATURES:
        if col not in df.columns:
            df[rename_map[col]] = 0.0
            continue
        rolling = grouped[col].rolling(window=window, min_periods=1)
        mean = rolling.mean().reset_index(level=0, drop=True)
        std = rolling.std().reset_index(level=0, drop=True).fillna(0.0)
        df[rename_map[col]] = (df[col] - mean) / (std + 1e-6)

    df = df.fillna(0.0)
    return df


def add_categorical_features(daily_profiles_df: pd.DataFrame) -> pd.DataFrame:
    """Add boolean columns flagging late-night/weekend logins and stacked anomalies."""
    df = daily_profiles_df.copy()

    # has_late_night_login: logons after 18:00 or before 06:00 happened today.
    # Proxy via 'after_hours_file_count' / 'usb_after_hours' — but to honour the
    # spec we capture any logon attempt outside office hours. We approximate by
    # checking the logon-deviation alongside the after-hours counts.
    has_logon_today = df.get("logon_count", 0) > 0
    has_afterhours_signal = (
        df.get("usb_after_hours", 0) > 0
    ) | (df.get("after_hours_file_count", 0) > 0)
    df["has_late_night_login"] = (has_logon_today & has_afterhours_signal).astype(bool)

    # Weekend logon: derived from day-of-week of the day column.
    dow = pd.to_datetime(df["day"]).dt.dayofweek
    df["has_weekend_login"] = (
        has_logon_today & dow.isin(settings.WEEKEND_DAYS)
    ).astype(bool)

    # has_suspicious_behavior: 2+ of the unusual signals fired today.
    signal_cols = [
        ("usb_insertions", 0),
        ("usb_after_hours", 0),
        ("sensitive_file_count", 0),
        ("external_email_count", 0),
        ("suspicious_keyword_count", 0),
        ("job_search_visits", 0),
        ("cloud_storage_visits", 0),
        ("suspicious_site_visits", 0),
        ("after_hours_file_count", 0),
    ]
    signal_count = sum(
        (df[col] > threshold).astype(int)
        for col, threshold in signal_cols
        if col in df.columns
    )
    df["has_suspicious_behavior"] = (signal_count >= 2).astype(bool)

    return df
