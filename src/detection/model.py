"""Detection models: Isolation Forest + Local Outlier Factor + ensemble.

Isolation Forest catches users whose behavior deviates from *their own*
30-day baseline (and from a global notion of normal). LOF catches users
whose behavior deviates from their *peer group* in feature space. They
catch different things; combining via `max` of normalized scores favors
recall — exactly the design principle for this project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.config import settings


def _normalize(raw: np.ndarray) -> np.ndarray:
    """Map raw decision/score values to 0..1 with 1 = most anomalous.

    Both IsolationForest.decision_function and LOF.score_samples return
    LARGER values for normal points and SMALLER (negative) for outliers,
    so the inversion below applies to both.
    """
    lo, hi = raw.min(), raw.max()
    return 1.0 - (raw - lo) / (hi - lo + 1e-6)


class InsiderThreatDetector:
    """Ensemble of Isolation Forest (personal baseline) + LOF (peer-group).

    Score is the element-wise max of the two normalized anomaly scores by
    default — flags a user if EITHER model thinks they look wrong, which
    is what we want when missing an insider is the costly error.
    """

    def __init__(
        self,
        contamination: float | None = None,
        ensemble_mode: str | None = None,
    ) -> None:
        self.iforest = IsolationForest(
            n_estimators=settings.N_ESTIMATORS,
            contamination=contamination if contamination is not None else settings.CONTAMINATION,
            max_samples="auto",
            random_state=settings.RANDOM_STATE,
            n_jobs=-1,
        )
        self.lof = LocalOutlierFactor(
            n_neighbors=settings.LOF_N_NEIGHBORS,
            novelty=True,
            contamination=contamination if contamination is not None else settings.CONTAMINATION,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.feature_names: list[str] | None = None
        self.ensemble_mode = ensemble_mode or settings.ENSEMBLE_MODE
        self._lof_subsample = settings.LOF_SUBSAMPLE

    # ----- properties used by tests / saving ----- #
    @property
    def model(self) -> IsolationForest:
        # Backwards-compatible alias used by SHAP and saved-model tests.
        return self.iforest

    def _select_features(self, df: pd.DataFrame) -> list[str]:
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric if c not in ("user", "day")]

    def train(self, normal_profiles_df: pd.DataFrame) -> "InsiderThreatDetector":
        """Fit IF on all normals, LOF on a random subsample for tractability."""
        self.feature_names = self._select_features(normal_profiles_df)
        X = normal_profiles_df[self.feature_names].to_numpy()
        X_scaled = self.scaler.fit_transform(X)
        self.iforest.fit(X_scaled)

        # LOF scoring cost is O(n_train · log n_train) PER query; cap train size.
        rng = np.random.default_rng(settings.RANDOM_STATE)
        if len(X_scaled) > self._lof_subsample:
            idx = rng.choice(len(X_scaled), size=self._lof_subsample, replace=False)
            X_lof = X_scaled[idx]
        else:
            X_lof = X_scaled
        self.lof.fit(X_lof)

        print(
            f"[DETECTION] IsolationForest fit on {len(X_scaled):,} normals, "
            f"LOF fit on {len(X_lof):,} (subsampled) with k={settings.LOF_N_NEIGHBORS}; "
            f"{len(self.feature_names)} features"
        )
        return self

    def score_components(self, profiles_df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return both individual anomaly scores plus the ensemble score."""
        if self.feature_names is None:
            raise RuntimeError("Detector must be trained before scoring")
        X_scaled = self.scaler.transform(profiles_df[self.feature_names].to_numpy())

        if_raw = self.iforest.decision_function(X_scaled)
        lof_raw = self.lof.score_samples(X_scaled)

        if_score = _normalize(if_raw)
        lof_score = _normalize(lof_raw)

        if self.ensemble_mode == "max":
            ensemble = np.maximum(if_score, lof_score)
        elif self.ensemble_mode == "mean":
            ensemble = 0.5 * (if_score + lof_score)
        else:
            raise ValueError(f"unknown ensemble_mode={self.ensemble_mode!r}")

        return {
            "iforest": if_score,
            "lof": lof_score,
            "ensemble": ensemble,
        }

    def score(self, profiles_df: pd.DataFrame) -> np.ndarray:
        """Backwards-compatible scoring entry point — returns the ensemble score."""
        return self.score_components(profiles_df)["ensemble"]
