"""Blend anomaly score + USB + after-hours + sensitive-file signals -> 0-100."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import settings


class RiskScorer:
    """Map (profile, anomaly_score) -> 0-100 risk + categorical threat level."""

    def score(
        self,
        profiles_df: pd.DataFrame,
        anomaly_scores: np.ndarray,
    ) -> pd.Series:
        base_risk = pd.Series(anomaly_scores, index=profiles_df.index) * 100

        usb_signal = (profiles_df["usb_insertions"] > 0).astype(int) * 20
        afterhours_signal = (profiles_df["usb_after_hours"] > 0).astype(int) * 15
        sensitive_signal = (profiles_df["sensitive_file_count"] > 0).astype(int) * 10

        # Sequence-detection signal (step 10c). Optional column — capped so
        # it can lift but not overwhelm the ML-based base risk.
        if "sequence_severity" in profiles_df.columns:
            seq_signal = profiles_df["sequence_severity"].fillna(0).clip(0, 25)
        else:
            seq_signal = 0

        risk = base_risk + usb_signal + afterhours_signal + sensitive_signal + seq_signal
        return risk.clip(0, 100)

    def threat_level(self, risk_scores: pd.Series) -> pd.Categorical:
        return pd.cut(
            risk_scores,
            bins=settings.THREAT_BINS,
            labels=settings.THREAT_LABELS,
            include_lowest=True,
        )
