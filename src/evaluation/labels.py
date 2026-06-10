"""Load CERT r4.2 ground-truth labels into a per-(user, day) malicious flag.

The CERT answers/ folder ships separately from the raw data. Each scenario
directory contains per-malicious-user CSVs whose rows enumerate the malicious
events (id, date, user, ...). This module reads any such CSVs it finds and
returns the set of (user, day) tuples flagged as malicious — the resolution
the detector operates at.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import settings

ANSWERS_DIR = settings.RAW_DIR / "answers"


def labels_available() -> bool:
    """True if at least one labels CSV is present under data/r4.2/answers/."""
    if not ANSWERS_DIR.exists():
        return False
    return any(ANSWERS_DIR.rglob("*.csv"))


def load_malicious_user_days() -> pd.DataFrame:
    """Return DataFrame [user, day, is_malicious=1] for all flagged events.

    Walks every CSV under answers/ recursively. CERT answer files vary slightly
    across scenarios; this loader tolerates that by requiring only `user` and
    `date` columns and ignoring the rest.
    """
    rows: list[pd.DataFrame] = []
    for csv_path in ANSWERS_DIR.rglob("*.csv"):
        try:
            # CERT answer CSVs are header-less, comma-separated event lines
            # whose first six positional columns are:
            #   source, event_id, date, user, pc, activity_or_payload
            # (a few rows have extra trailing fields — usecols caps it at 4).
            df = pd.read_csv(
                csv_path,
                header=None,
                usecols=[0, 1, 2, 3],
                names=["source", "event_id", "date", "user"],
                engine="python",
                on_bad_lines="skip",
            )
        except Exception as exc:
            print(f"  [WARN] could not read {csv_path.name}: {exc}")
            continue

        if df.empty or "user" not in df.columns or "date" not in df.columns:
            print(f"  [WARN] {csv_path.name} empty or malformed — skipped")
            continue

        df["date"] = pd.to_datetime(
            df["date"], errors="coerce", format="%m/%d/%Y %H:%M:%S"
        )
        df = df.dropna(subset=["user", "date"])
        df["day"] = df["date"].dt.normalize()
        df["scenario"] = csv_path.parent.name
        rows.append(df[["user", "day", "scenario"]])

    if not rows:
        return pd.DataFrame(columns=["user", "day", "scenario", "is_malicious"])

    labels = pd.concat(rows, ignore_index=True).drop_duplicates(["user", "day"])
    labels["is_malicious"] = 1
    return labels


def load_malicious_users(scenario_prefix: str = "r4.2") -> set[str]:
    """Return the set of user IDs labeled malicious in the given release.

    Used at TRAINING time to exclude these users from the Isolation Forest
    fit, honoring PROJECT.md design principle #1 ('train on normal only').
    Returns an empty set if labels are missing — caller can then fall back
    to unsupervised fit-on-everything.
    """
    if not labels_available():
        return set()
    labels = load_malicious_user_days()
    if labels.empty:
        return set()
    matching = labels[labels["scenario"].str.startswith(scenario_prefix)]
    return set(matching["user"].unique())


def attach_labels(results_df: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join labels onto results; non-malicious user-days get is_malicious=0."""
    merged = results_df.merge(
        labels_df[["user", "day", "is_malicious"]],
        on=["user", "day"],
        how="left",
    )
    merged["is_malicious"] = merged["is_malicious"].fillna(0).astype(int)
    return merged
