"""Tests for the detection ensemble (Isolation Forest + LOF)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.detection.model import InsiderThreatDetector


@pytest.fixture
def fake_profiles() -> pd.DataFrame:
    """Synthetic profiles: 200 normals around the origin + a few outliers."""
    rng = np.random.default_rng(0)
    n_normal = 200
    n_outlier = 5
    feats = ["f1", "f2", "f3"]
    normal = rng.normal(0, 1, size=(n_normal, 3))
    outlier = rng.normal(10, 0.1, size=(n_outlier, 3))
    X = np.vstack([normal, outlier])
    df = pd.DataFrame(X, columns=feats)
    df.insert(0, "day", pd.date_range("2020-01-01", periods=len(df)))
    df.insert(0, "user", [f"U{i}" for i in range(len(df))])
    return df


def test_train_scores_in_unit_range(fake_profiles):
    detector = InsiderThreatDetector(contamination=0.05)
    detector._lof_subsample = 100   # small for fast tests
    detector.train(fake_profiles)
    scores = detector.score(fake_profiles)
    assert scores.shape == (len(fake_profiles),)
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0


def test_outliers_score_higher_than_normals(fake_profiles):
    detector = InsiderThreatDetector(contamination=0.05)
    detector._lof_subsample = 100
    detector.train(fake_profiles)
    scores = detector.score(fake_profiles)
    # last 5 rows were the synthetic outliers
    avg_normal = scores[:-5].mean()
    avg_outlier = scores[-5:].mean()
    assert avg_outlier > avg_normal


def test_score_components_returns_all_three(fake_profiles):
    detector = InsiderThreatDetector(contamination=0.05)
    detector._lof_subsample = 100
    detector.train(fake_profiles)
    out = detector.score_components(fake_profiles)
    assert set(out.keys()) == {"iforest", "lof", "ensemble"}
    n = len(fake_profiles)
    assert all(out[k].shape == (n,) for k in out)


def test_ensemble_max_dominates_lower_score(fake_profiles):
    detector = InsiderThreatDetector(contamination=0.05, ensemble_mode="max")
    detector._lof_subsample = 100
    detector.train(fake_profiles)
    out = detector.score_components(fake_profiles)
    # ensemble == elementwise max of the two component scores
    expected = np.maximum(out["iforest"], out["lof"])
    np.testing.assert_allclose(out["ensemble"], expected)


def test_ensemble_mean_is_average(fake_profiles):
    detector = InsiderThreatDetector(contamination=0.05, ensemble_mode="mean")
    detector._lof_subsample = 100
    detector.train(fake_profiles)
    out = detector.score_components(fake_profiles)
    expected = 0.5 * (out["iforest"] + out["lof"])
    np.testing.assert_allclose(out["ensemble"], expected)


def test_score_before_train_raises(fake_profiles):
    detector = InsiderThreatDetector(contamination=0.05)
    with pytest.raises(RuntimeError, match="trained"):
        detector.score(fake_profiles)
