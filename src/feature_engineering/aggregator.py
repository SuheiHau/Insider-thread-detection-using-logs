"""Per-source aggregation: raw events -> one row per user per day.

The most important transformation in the pipeline. Each function takes a
cleaned event DataFrame and returns daily summaries keyed by [user, day].
"""
from __future__ import annotations

from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.config import settings


# ---------------------------------------------------------------------------
# Logon
# ---------------------------------------------------------------------------
def aggregate_logon(df_logon: pd.DataFrame) -> pd.DataFrame:
    """Daily logon counts + paired session duration + unpaired logoffs.

    A "failed_login" here means a logoff with no preceding logon for that user
    (the closest free signal in CERT for a session anomaly).
    """
    df = df_logon.sort_values(["user", "date"]).copy()
    df["activity_lc"] = df["activity"].str.lower()

    is_logon = df["activity_lc"] == "logon"
    is_logoff = df["activity_lc"] == "logoff"

    daily = (
        df.assign(
            is_logon=is_logon.astype(int),
            is_logoff=is_logoff.astype(int),
        )
        .groupby(["user", "day"], as_index=False)
        .agg(
            logon_count=("is_logon", "sum"),
            logoff_count=("is_logoff", "sum"),
        )
    )

    # Pair logons with the next logoff for the same user; compute mean session.
    sessions = _pair_sessions(df[is_logon | is_logoff])
    if not sessions.empty:
        session_daily = (
            sessions.groupby(["user", "day"], as_index=False)
            .agg(avg_session_duration=("duration_min", "mean"))
        )
        daily = daily.merge(session_daily, on=["user", "day"], how="left")
    else:
        daily["avg_session_duration"] = 0.0
    daily["avg_session_duration"] = daily["avg_session_duration"].fillna(0.0)

    # failed_logins = logoff_count - paired_logoffs (per user/day)
    if not sessions.empty:
        paired = (
            sessions.groupby(["user", "day"], as_index=False)
            .size()
            .rename(columns={"size": "paired_logoffs"})
        )
        daily = daily.merge(paired, on=["user", "day"], how="left")
        daily["paired_logoffs"] = daily["paired_logoffs"].fillna(0).astype(int)
    else:
        daily["paired_logoffs"] = 0
    daily["failed_logins"] = (daily["logoff_count"] - daily["paired_logoffs"]).clip(lower=0)
    daily = daily.drop(columns=["paired_logoffs"])

    return daily


def _pair_sessions(events: pd.DataFrame) -> pd.DataFrame:
    """Pair each logon with the next logoff for the same user.

    Returns a DataFrame of [user, day, duration_min] rows for paired sessions.
    """
    if events.empty:
        return pd.DataFrame(columns=["user", "day", "duration_min"])

    events = events.sort_values(["user", "date"]).reset_index(drop=True)
    events["next_activity"] = events.groupby("user")["activity_lc"].shift(-1)
    events["next_date"] = events.groupby("user")["date"].shift(-1)

    paired = events[
        (events["activity_lc"] == "logon")
        & (events["next_activity"] == "logoff")
    ].copy()
    paired["duration_min"] = (
        (paired["next_date"] - paired["date"]).dt.total_seconds() / 60.0
    )
    # day on which the logon happened (anchors the session)
    return paired[["user", "day", "duration_min"]]


# ---------------------------------------------------------------------------
# Device (USB)
# ---------------------------------------------------------------------------
def aggregate_device(df_device: pd.DataFrame) -> pd.DataFrame:
    df = df_device.copy()
    df["activity_lc"] = df["activity"].str.lower()
    is_connect = df["activity_lc"] == "connect"

    df["is_connect"] = is_connect.astype(int)
    df["is_connect_afterhours"] = (is_connect & df["is_afterhours"]).astype(int)

    daily = (
        df.groupby(["user", "day"], as_index=False)
        .agg(
            usb_insertions=("is_connect", "sum"),
            usb_after_hours=("is_connect_afterhours", "sum"),
        )
    )
    return daily


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------
def aggregate_file(df_file: pd.DataFrame) -> pd.DataFrame:
    df = df_file.copy()
    fname = df["filename"].fillna("").str.lower()

    kw_pattern = "|".join(settings.SENSITIVE_FILE_KEYWORDS)
    df["is_sensitive"] = fname.str.contains(kw_pattern, regex=True, na=False).astype(int)

    if "size" in df.columns and pd.api.types.is_numeric_dtype(df["size"]):
        is_large = df["size"] > 100_000_000
    else:
        is_large = fname.str.contains("large", na=False)
    df["is_large"] = is_large.astype(int)
    df["is_afterhours_int"] = df["is_afterhours"].astype(int)
    df["event_one"] = 1

    daily = (
        df.groupby(["user", "day"], as_index=False)
        .agg(
            file_access_count=("event_one", "sum"),
            sensitive_file_count=("is_sensitive", "sum"),
            large_file_count=("is_large", "sum"),
            after_hours_file_count=("is_afterhours_int", "sum"),
        )
    )
    return daily


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------
def aggregate_email(df_email: pd.DataFrame) -> pd.DataFrame:
    df = df_email.copy()
    df["to"] = df["to"].fillna("")
    df["content"] = df["content"].fillna("")
    if "attachments" not in df.columns:
        df["attachments"] = 0
    df["attachments"] = pd.to_numeric(df["attachments"], errors="coerce").fillna(0)

    company = settings.COMPANY_DOMAIN.lower()
    to_lower = df["to"].str.lower()
    # "external" = at least one recipient whose domain is NOT the company domain.
    df["is_external"] = to_lower.apply(
        lambda s: any(("@" in r) and (not r.split("@", 1)[1].startswith(company))
                      for r in s.split(";") if r.strip())
    ).astype(int)

    kw_pattern = "|".join(settings.SUSPICIOUS_KEYWORDS)
    df["has_suspicious_kw"] = (
        df["content"].str.lower().str.contains(kw_pattern, regex=True, na=False).astype(int)
    )
    df["event_one"] = 1

    daily = (
        df.groupby(["user", "day"], as_index=False)
        .agg(
            emails_sent=("event_one", "sum"),
            external_email_count=("is_external", "sum"),
            attachment_count_total=("attachments", "sum"),
            suspicious_keyword_count=("has_suspicious_kw", "sum"),
        )
    )
    return daily


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
_JOB_SET = tuple(settings.JOB_SEARCH_DOMAINS)
_CLOUD_SET = tuple(settings.CLOUD_STORAGE_DOMAINS)
_SUS_SET = tuple(settings.SUSPICIOUS_DOMAINS)


def _bucket_domains(urls: pd.Series) -> pd.DataFrame:
    """Vectorised URL -> (is_job, is_cloud, is_sus) classification."""
    # urlparse in vector form would be slow; use simple str ops.
    lowered = urls.fillna("").str.lower()
    # Strip scheme then take everything up to first '/'.
    no_scheme = lowered.str.replace(r"^https?://", "", regex=True)
    host = no_scheme.str.split("/", n=1).str[0]

    def _match(series, needles):
        # contains() with regex=False so dots are literal
        pat = "|".join(n.replace(".", r"\.") for n in needles)
        return series.str.contains(pat, regex=True, na=False)

    return pd.DataFrame(
        {
            "is_job": _match(host, _JOB_SET).astype(int),
            "is_cloud": _match(host, _CLOUD_SET).astype(int),
            "is_sus": _match(host, _SUS_SET).astype(int),
        }
    )


def aggregate_http(df_http: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one chunk (or the full df) of http events to daily summary.

    Chunks can be re-aggregated (groupby-sum) afterwards across the full file.
    """
    if df_http.empty:
        return pd.DataFrame(
            columns=["user", "day", "job_search_visits", "cloud_storage_visits", "suspicious_site_visits"]
        )
    buckets = _bucket_domains(df_http["url"])
    df = df_http[["user", "day"]].join(buckets)
    daily = (
        df.groupby(["user", "day"], as_index=False)
        .agg(
            job_search_visits=("is_job", "sum"),
            cloud_storage_visits=("is_cloud", "sum"),
            suspicious_site_visits=("is_sus", "sum"),
        )
    )
    return daily
