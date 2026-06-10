"""Orchestrator: load -> clean -> aggregate -> merge -> save daily profiles."""
from __future__ import annotations

import pandas as pd

from src.config import settings
from src.preprocessing.clean import clean
from src.preprocessing.loader import load_csv, load_http_chunks
from src.feature_engineering.aggregator import (
    aggregate_device,
    aggregate_email,
    aggregate_file,
    aggregate_http,
    aggregate_logon,
)
from src.feature_engineering.features import (
    add_categorical_features,
    compute_baseline_features,
)


def build_daily_profiles() -> pd.DataFrame:
    """Build data/processed/daily_profiles.parquet. Returns the same DataFrame."""

    print("[BUILD] Loading + cleaning logon...")
    df_logon = clean(load_csv("logon"))
    print(f"  logon events: {len(df_logon):,}")
    logon_daily = aggregate_logon(df_logon)
    del df_logon

    print("[BUILD] Loading + cleaning device...")
    df_device = clean(load_csv("device"))
    print(f"  device events: {len(df_device):,}")
    device_daily = aggregate_device(df_device)
    del df_device

    print("[BUILD] Loading + cleaning file...")
    df_file = clean(load_csv("file"))
    print(f"  file events: {len(df_file):,}")
    file_daily = aggregate_file(df_file)
    del df_file

    print("[BUILD] Loading + cleaning email...")
    df_email = clean(load_csv("email"))
    print(f"  email events: {len(df_email):,}")
    email_daily = aggregate_email(df_email)
    del df_email

    print("[BUILD] Streaming http chunks...")
    http_pieces = []
    total_http = 0
    for i, chunk in enumerate(load_http_chunks(), start=1):
        chunk_clean = clean(chunk)
        total_http += len(chunk_clean)
        http_pieces.append(aggregate_http(chunk_clean))
        print(f"  chunk {i}: {len(chunk_clean):,} rows  (cumulative {total_http:,})")
    if http_pieces:
        http_daily = (
            pd.concat(http_pieces, ignore_index=True)
            .groupby(["user", "day"], as_index=False)
            .sum()
        )
    else:
        http_daily = pd.DataFrame(
            columns=["user", "day", "job_search_visits", "cloud_storage_visits", "suspicious_site_visits"]
        )

    print("[BUILD] Merging daily summaries on [user, day]...")
    merged = logon_daily.merge(device_daily, on=["user", "day"], how="outer")
    merged = merged.merge(file_daily, on=["user", "day"], how="outer")
    merged = merged.merge(email_daily, on=["user", "day"], how="outer")
    merged = merged.merge(http_daily, on=["user", "day"], how="outer")
    merged = merged.fillna(0)

    print("[BUILD] Computing baseline-deviation features...")
    merged = compute_baseline_features(merged, window_days=settings.ROLLING_WINDOW_DAYS)

    print("[BUILD] Adding categorical signals...")
    merged = add_categorical_features(merged)

    out_path = settings.PROCESSED_DIR / "daily_profiles.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"[BUILD] Wrote {out_path}")

    _print_summary(merged)
    return merged


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=" * 70)
    print("DAILY PROFILES — SUMMARY")
    print("=" * 70)
    print(f"  Unique users:  {df['user'].nunique()}")
    print(f"  Date range:    {df['day'].min()}  ->  {df['day'].max()}")
    print(f"  Total rows:    {len(df):,}")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    print(f"  Numeric features ({len(numeric_cols)}):")
    head = df[numeric_cols].agg(["min", "mean", "max"]).T.head(10)
    print(head.to_string())
    print()
    print("First 3 rows:")
    print(df.head(3).to_string())
    print("=" * 70)


if __name__ == "__main__":
    build_daily_profiles()
