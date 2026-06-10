"""Scan per-user event streams for declared suspicious patterns.

Algorithm (per user):
  1. Merge logon, device, file events into a single time-sorted stream.
  2. For each pattern, walk the stream; for each event matching step 0,
     try to satisfy steps 1..N within the configured time window, honoring
     same-PC / after-hours constraints.
  3. Emit one match per successful walk, anchored to the LAST step's
     timestamp (the "moment the attack completes").

Output: DataFrame [user, day, pattern, severity_boost, window_start,
                   window_end, events, pc].
"""
from __future__ import annotations

from datetime import timedelta
from typing import Iterable

import pandas as pd

from src.preprocessing.clean import clean
from src.preprocessing.loader import load_csv
from src.sequences.patterns import PATTERNS, Pattern


_STREAM_COLS = ["source", "date", "user", "pc", "activity", "filename", "is_afterhours"]


def _build_stream(df_logon, df_device, df_file) -> pd.DataFrame:
    """Concatenate cleaned event DFs into a single column-aligned stream."""
    parts = []
    for df in (df_logon, df_device, df_file):
        keep = [c for c in _STREAM_COLS if c in df.columns]
        sub = df[keep].copy()
        for missing in (set(_STREAM_COLS) - set(keep)):
            sub[missing] = pd.NA
        parts.append(sub[_STREAM_COLS])
    stream = pd.concat(parts, ignore_index=True)
    return stream.sort_values(["user", "date"]).reset_index(drop=True)


def _walk_pattern(events: list[dict], pattern: Pattern) -> list[dict]:
    """Return all matches of `pattern` within one user's chronological event list."""
    matches: list[dict] = []
    n_steps = len(pattern.steps)
    if n_steps == 0 or not events:
        return matches

    window = timedelta(minutes=pattern.window_minutes)

    for i, anchor in enumerate(events):
        if not pattern.steps[0](anchor):
            continue
        if pattern.require_after_hours and not bool(anchor.get("is_afterhours")):
            continue

        chain = [anchor]
        cursor = 1
        for j in range(i + 1, len(events)):
            if anchor["date"] is pd.NaT or events[j]["date"] - anchor["date"] > window:
                break
            ev = events[j]
            if pattern.steps[cursor](ev):
                if pattern.require_same_pc and ev.get("pc") != anchor.get("pc"):
                    continue
                if pattern.require_after_hours and not bool(ev.get("is_afterhours")):
                    continue
                chain.append(ev)
                cursor += 1
                if cursor == n_steps:
                    end = chain[-1]["date"]
                    matches.append({
                        "pattern": pattern.name,
                        "severity_boost": pattern.severity_boost,
                        "window_start": anchor["date"],
                        "window_end": end,
                        "events": [e.get("activity") or e.get("filename") or e.get("source")
                                   for e in chain],
                        "pc": anchor.get("pc"),
                    })
                    break
    return matches


def scan_stream(stream: pd.DataFrame, patterns: Iterable[Pattern] = PATTERNS) -> pd.DataFrame:
    """Run every pattern against every user's event sub-stream."""
    rows: list[dict] = []
    for user, sub in stream.groupby("user", sort=False):
        events = sub.to_dict("records")
        for pattern in patterns:
            for m in _walk_pattern(events, pattern):
                m["user"] = user
                m["day"] = pd.Timestamp(m["window_end"]).normalize()
                rows.append(m)
    if not rows:
        return pd.DataFrame(columns=[
            "user", "day", "pattern", "severity_boost",
            "window_start", "window_end", "events", "pc",
        ])
    return pd.DataFrame(rows)


def detect_all() -> pd.DataFrame:
    """End-to-end: load + clean event sources, scan, return matches."""
    df_logon = clean(load_csv("logon"))
    df_device = clean(load_csv("device"))
    df_file = clean(load_csv("file"))
    stream = _build_stream(df_logon, df_device, df_file)
    return scan_stream(stream)
