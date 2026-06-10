"""Tests for SHAP-based feature attribution."""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import settings
from src.explainability.shap_explainer import (
    FeatureAttribution,
    SHAPExplainer,
    get_explainer,
)


@pytest.fixture(scope="module")
def datasets():
    results = pd.read_parquet(settings.PROCESSED_DIR / "results.parquet")
    profiles = pd.read_parquet(settings.PROCESSED_DIR / "daily_profiles.parquet")
    results["day"] = pd.to_datetime(results["day"])
    profiles["day"] = pd.to_datetime(profiles["day"])
    return results, profiles


@pytest.fixture(scope="module")
def explainer():
    return get_explainer()


def test_get_explainer_is_singleton():
    a = get_explainer()
    b = get_explainer()
    assert a is b


def test_shap_values_shape_matches_features(explainer, datasets):
    _, profiles = datasets
    sample = profiles.head(3)
    vals = explainer.shap_values(sample)
    assert vals.shape == (3, len(explainer.feature_names))


def test_top_features_returns_ranked_attributions(explainer, datasets):
    _, profiles = datasets
    attrs = explainer.top_features(profiles.head(1), row_index=0, top_n=5)
    assert len(attrs) == 5
    assert all(isinstance(a, FeatureAttribution) for a in attrs)
    magnitudes = [abs(a.shap_value) for a in attrs]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert all(a.direction in ("anomaly", "normal") for a in attrs)


def test_worst_day_picks_highest_risk(explainer, datasets):
    results, profiles = datasets
    user = results.sort_values("risk_score", ascending=False).iloc[0]["user"]
    worst = explainer.worst_day(results, profiles, user)
    assert len(worst) == 1
    assert worst.iloc[0]["user"] == user
    # The worst day's risk should match the maximum for that user.
    user_max = results[results["user"] == user]["risk_score"].max()
    user_results_for_worst = results[
        (results["user"] == user) & (results["day"] == worst.iloc[0]["day"])
    ]
    assert float(user_results_for_worst["risk_score"].iloc[0]) == pytest.approx(user_max)


def test_worst_day_unknown_user_raises(explainer, datasets):
    results, profiles = datasets
    with pytest.raises(ValueError):
        explainer.worst_day(results, profiles, "NOT_A_USER_999")
