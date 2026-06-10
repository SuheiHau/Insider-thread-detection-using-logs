"""Raw CERT r4.2 loaders. Small files load whole; http.csv yields chunks."""
from __future__ import annotations

from typing import Iterator

import pandas as pd

from src.config import settings


def load_csv(name: str) -> pd.DataFrame:
    """Load one of the small CERT csvs (logon/device/file/email) into memory.

    Dates in the CERT dataset come in mixed M/D/YYYY formats — parsed with
    dayfirst=False so '01/02/2010' is January 2, not February 1.
    """
    if name == "http":
        raise ValueError("http.csv is too large; use load_http_chunks() instead")
    path = settings.RAW_FILES[name]
    df = pd.read_csv(path, parse_dates=["date"], low_memory=False)
    df["source"] = name
    return df


def load_http_chunks(chunk_size: int | None = None) -> Iterator[pd.DataFrame]:
    """Yield chunks of http.csv. Required because the full file does not fit."""
    chunk_size = chunk_size or settings.CHUNK_SIZE
    path = settings.RAW_FILES["http"]
    for chunk in pd.read_csv(
        path,
        parse_dates=["date"],
        chunksize=chunk_size,
        low_memory=False,
    ):
        chunk["source"] = "http"
        yield chunk


def inspect_files() -> None:
    """Print row counts, columns, and date range for each raw file."""
    print("=" * 70)
    print("CERT r4.2 — Raw File Inspection")
    print("=" * 70)
    for name in ("logon", "device", "file", "email"):
        df = load_csv(name)
        print(
            f"{name:7s}: {len(df):>10,} rows | "
            f"cols={list(df.columns)} | "
            f"dates {df['date'].min()} -> {df['date'].max()}"
        )

    total = 0
    min_d, max_d = None, None
    cols = None
    for chunk in load_http_chunks():
        if cols is None:
            cols = list(chunk.columns)
        total += len(chunk)
        cmin, cmax = chunk["date"].min(), chunk["date"].max()
        min_d = cmin if min_d is None or cmin < min_d else min_d
        max_d = cmax if max_d is None or cmax > max_d else max_d
    print(
        f"{'http':7s}: {total:>10,} rows | cols={cols} | "
        f"dates {min_d} -> {max_d}  (read in chunks of {settings.CHUNK_SIZE:,})"
    )
    print("=" * 70)


if __name__ == "__main__":
    inspect_files()
