"""SHAP feature attribution for the trained Isolation Forest.

Turns the model's anomaly score into evidence: for any user-day we can say
"these are the top features that drove the score, and by how much."

For sklearn's IsolationForest, `shap.TreeExplainer` decomposes the model's
`decision_function` (negative = more anomalous). A NEGATIVE SHAP value means
the feature pushed the user toward anomaly; positive pushed them toward
normal. We surface the most influential features by absolute magnitude.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import settings


@dataclass
class FeatureAttribution:
    feature: str
    value: float
    shap_value: float
    direction: str  # "anomaly" if pushes toward anomalous, "normal" otherwise

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "value": round(self.value, 3),
            "shap_value": round(self.shap_value, 4),
            "direction": self.direction,
        }


class SHAPExplainer:
    """Cached wrapper around shap.TreeExplainer for our Isolation Forest."""

    def __init__(self):
        self.model = joblib.load(settings.MODELS_DIR / "isolation_forest.joblib")
        self.scaler = joblib.load(settings.MODELS_DIR / "scaler.joblib")
        self.feature_names: list[str] = joblib.load(
            settings.MODELS_DIR / "feature_names.joblib"
        )
        self._explainer = shap.TreeExplainer(self.model)

    def shap_values(self, profiles_df: pd.DataFrame) -> np.ndarray:
        """Return SHAP values for the given user-day rows (n_rows, n_features)."""
        X = self.scaler.transform(profiles_df[self.feature_names].to_numpy())
        vals = self._explainer.shap_values(X)
        return np.asarray(vals)

    def top_features(
        self,
        profiles_df: pd.DataFrame,
        row_index: int = 0,
        top_n: int = 5,
    ) -> list[FeatureAttribution]:
        """Top N features driving the score for a single row (ranked by |shap|)."""
        vals = self.shap_values(profiles_df.iloc[[row_index]])
        row = vals[0]
        order = np.argsort(-np.abs(row))[:top_n]
        attributions: list[FeatureAttribution] = []
        for idx in order:
            feat = self.feature_names[idx]
            shap_v = float(row[idx])
            raw_v = float(profiles_df.iloc[row_index][feat])
            attributions.append(FeatureAttribution(
                feature=feat,
                value=raw_v,
                shap_value=shap_v,
                # IsolationForest decision_function is more negative for anomalies,
                # so a negative SHAP value pushed the user toward anomaly.
                direction="anomaly" if shap_v < 0 else "normal",
            ))
        return attributions

    def worst_day(
        self,
        results_df: pd.DataFrame,
        profiles_df: pd.DataFrame,
        user_id: str,
    ) -> pd.DataFrame:
        """Return the user-day profile row for the user's single highest risk day."""
        user_results = results_df[results_df["user"] == user_id]
        if user_results.empty:
            raise ValueError(f"user {user_id} not in results")
        worst_day = user_results.sort_values("risk_score", ascending=False).iloc[0]["day"]
        match = profiles_df[
            (profiles_df["user"] == user_id) & (profiles_df["day"] == worst_day)
        ]
        if match.empty:
            raise ValueError(f"profile for {user_id} on {worst_day} not found")
        return match


@lru_cache(maxsize=1)
def get_explainer() -> SHAPExplainer:
    """Module-level singleton — TreeExplainer construction is the expensive part."""
    return SHAPExplainer()
