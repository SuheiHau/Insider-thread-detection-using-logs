"""End-to-end smoke tests for the daily profile pipeline."""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import settings


@pytest.fixture(scope="module")
def profiles():
    path = settings.PROCESSED_DIR / "daily_profiles.parquet"
    if not path.exists():
        from src.feature_engineering.builder import build_daily_profiles
        build_daily_profiles()
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def results():
    path = settings.PROCESSED_DIR / "results.parquet"
    if not path.exists():
        pytest.skip("results.parquet missing — run `python train.py` first")
    return pd.read_parquet(path)


def test_daily_profiles_no_nan(profiles):
    numeric_cols = profiles.select_dtypes(include=["number"]).columns
    assert profiles[numeric_cols].isna().sum().sum() == 0


def test_risk_scores_in_range(results):
    assert (results["risk_score"] >= 0).all()
    assert (results["risk_score"] <= 100).all()


def test_threat_levels_valid(results):
    valid = set(settings.THREAT_LABELS)
    assert set(results["threat_level"].unique()).issubset(valid)
