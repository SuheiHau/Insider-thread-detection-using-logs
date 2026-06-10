"""Day-by-day chronological replay of the scored pipeline.

Useful for demos and for validating that scoring + alerting work
incrementally. The simulator does NOT re-train or re-score — it iterates the
already-scored `results.parquet`/`sequences.parquet` in calendar order and
emits one summary tick per day. Optional `delay_seconds` slows playback so
operators can watch the SIEM react in real time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.config import settings


@dataclass
class Tick:
    """One day of simulated SIEM state."""
    day: str
    user_days: int
    critical: int
    high: int
    medium: int
    low: int
    sequence_matches: int
    top_alerts: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


class Simulator:
    """Replay scored results day-by-day.

    Pass `results` / `sequences` DataFrames directly for tests, or rely on the
    defaults which load `data/processed/results.parquet` and
    `data/processed/sequences.parquet`.
    """

    def __init__(
        self,
        results: pd.DataFrame | None = None,
        sequences: pd.DataFrame | None = None,
        top_n_per_tick: int = 5,
    ):
        if results is None:
            results = pd.read_parquet(settings.PROCESSED_DIR / "results.parquet")
        if sequences is None:
            seq_path = settings.PROCESSED_DIR / "sequences.parquet"
            sequences = (
                pd.read_parquet(seq_path)
                if seq_path.exists()
                else pd.DataFrame(columns=["user", "day", "pattern"])
            )
        self.results = results.copy()
        self.results["day"] = pd.to_datetime(self.results["day"])
        self.sequences = sequences.copy()
        if len(self.sequences):
            self.sequences["day"] = pd.to_datetime(self.sequences["day"])
        self.top_n_per_tick = top_n_per_tick

    def _window(
        self, start: date | None, end: date | None
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        s = pd.Timestamp(start) if start else self.results["day"].min()
        e = pd.Timestamp(end) if end else self.results["day"].max()
        if s > e:
            raise ValueError(f"start {s.date()} is after end {e.date()}")
        return s, e

    def _tick_for_day(self, day: pd.Timestamp) -> Tick:
        day_results = self.results[self.results["day"] == day]
        counts = day_results["threat_level"].value_counts().to_dict()
        seq_today = (
            int((self.sequences["day"] == day).sum())
            if len(self.sequences) else 0
        )
        top = day_results.sort_values("risk_score", ascending=False).head(self.top_n_per_tick)
        return Tick(
            day=day.strftime("%Y-%m-%d"),
            user_days=int(len(day_results)),
            critical=int(counts.get("Critical", 0)),
            high=int(counts.get("High", 0)),
            medium=int(counts.get("Medium", 0)),
            low=int(counts.get("Low", 0)),
            sequence_matches=seq_today,
            top_alerts=[
                {
                    "user": str(row["user"]),
                    "risk_score": round(float(row["risk_score"]), 1),
                    "threat_level": str(row["threat_level"]),
                }
                for _, row in top.iterrows()
            ],
        )

    def replay(
        self,
        start: date | None = None,
        end: date | None = None,
        delay_seconds: float = 0.0,
        skip_quiet_days: bool = False,
    ) -> Iterator[Tick]:
        """Yield one Tick per day in [start, end]; sleep `delay_seconds` between."""
        s, e = self._window(start, end)
        days = sorted(
            self.results.loc[
                (self.results["day"] >= s) & (self.results["day"] <= e),
                "day",
            ].unique()
        )
        for d in days:
            tick = self._tick_for_day(pd.Timestamp(d))
            if skip_quiet_days and tick.critical == 0 and tick.high == 0:
                continue
            yield tick
            if delay_seconds > 0:
                time.sleep(delay_seconds)
