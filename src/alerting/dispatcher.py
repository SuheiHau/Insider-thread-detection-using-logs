"""Scan scored results, find new high-risk alerts, send through channels."""
from __future__ import annotations

from datetime import timedelta
from typing import Iterable

import pandas as pd

from src.alerting.channels import Channel, build_channels
from src.alerting.log import Alert, AlertLog
from src.config import settings


def results_to_alerts(
    results_df: pd.DataFrame,
    threshold: float | None = None,
    lookback_days: int | None = None,
) -> list[Alert]:
    """Turn scored user-days into Alert objects above the threshold.

    Lookback caps how far back we scan from the dataset's most recent day.
    Higher risk first, then newest first.
    """
    threshold = threshold if threshold is not None else settings.ALERT_THRESHOLD
    lookback_days = lookback_days if lookback_days is not None else settings.ALERT_LOOKBACK_DAYS

    df = results_df.copy()
    df["day"] = pd.to_datetime(df["day"])
    if lookback_days is not None and lookback_days > 0:
        cutoff = df["day"].max() - timedelta(days=lookback_days)
        df = df[df["day"] >= cutoff]
    df = df[df["risk_score"] >= threshold]
    df = df.sort_values(["risk_score", "day"], ascending=[False, False])

    out: list[Alert] = []
    for _, row in df.iterrows():
        out.append(Alert(
            user=str(row["user"]),
            day=row["day"].date(),
            risk_score=float(row["risk_score"]),
            threat_level=str(row["threat_level"]),
        ))
    return out


class AlertDispatcher:
    """Coordinates channel delivery + dedup logging."""

    def __init__(
        self,
        channels: list[Channel] | None = None,
        log: AlertLog | None = None,
    ):
        self.channels = channels if channels is not None else build_channels(settings.ALERT_CHANNELS)
        self.log = log if log is not None else AlertLog()

    def active_channels(self) -> list[Channel]:
        return [c for c in self.channels if c.available]

    def dispatch(
        self,
        alerts: Iterable[Alert],
        max_per_run: int | None = None,
        dry_run: bool = False,
    ) -> dict:
        """Send each new alert through every active channel; log on first success.

        Returns a summary dict suitable for printing or returning from an API.
        """
        alerts = list(alerts)
        max_per_run = max_per_run if max_per_run is not None else settings.ALERT_MAX_PER_RUN
        unsent = self.log.filter_new(alerts)
        already_sent = len(alerts) - len(unsent)
        new_alerts = unsent[:max_per_run]
        deferred = max(0, len(unsent) - len(new_alerts))

        active = self.active_channels()
        per_channel = {c.name: 0 for c in active}
        delivered = 0

        for alert in new_alerts:
            channels_used: list[str] = []
            for ch in active:
                if dry_run:
                    per_channel[ch.name] += 1
                    continue
                if ch.send(alert):
                    channels_used.append(ch.name)
                    per_channel[ch.name] += 1
            if dry_run:
                delivered += 1
            elif channels_used:
                self.log.mark_sent(alert, channels_used)
                delivered += 1

        return {
            "scanned":         len(alerts),
            "already_sent":    already_sent,
            "deferred_by_max": deferred,
            "queued":          len(new_alerts),
            "delivered":       delivered,
            "per_channel":     per_channel,
            "active_channels": [c.name for c in active],
            "dry_run":         dry_run,
        }
