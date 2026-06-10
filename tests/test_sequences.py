"""Tests for the sequence-detection module — synthetic streams only."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from src.sequences.detector import scan_stream
from src.sequences.patterns import PATTERNS


def _event(source, ts, **kw):
    base = {
        "source": source, "date": pd.Timestamp(ts), "user": "U1",
        "pc": "PC-1", "activity": None, "filename": None,
        "is_afterhours": False,
    }
    base.update(kw)
    return base


def _stream(events):
    if not events:
        return pd.DataFrame(columns=["source", "date", "user", "pc",
                                     "activity", "filename", "is_afterhours"])
    return pd.DataFrame(events).sort_values(["user", "date"]).reset_index(drop=True)


def test_off_hours_usb_exfil_fires_when_after_hours():
    events = [
        _event("device", "2010-06-01 22:00:00", activity="Connect", is_afterhours=True),
        _event("file", "2010-06-01 22:05:00", filename="report.pdf", is_afterhours=True),
    ]
    matches = scan_stream(_stream(events))
    assert any(m == "off_hours_usb_exfil" for m in matches["pattern"])


def test_off_hours_usb_exfil_skipped_during_office_hours():
    events = [
        _event("device", "2010-06-01 10:00:00", activity="Connect", is_afterhours=False),
        _event("file", "2010-06-01 10:05:00", filename="report.pdf", is_afterhours=False),
    ]
    matches = scan_stream(_stream(events))
    assert "off_hours_usb_exfil" not in set(matches["pattern"])


def test_off_hours_usb_exfil_requires_same_pc():
    events = [
        _event("device", "2010-06-01 22:00:00", pc="PC-1",
               activity="Connect", is_afterhours=True),
        _event("file", "2010-06-01 22:05:00", pc="PC-2",
               filename="report.pdf", is_afterhours=True),
    ]
    matches = scan_stream(_stream(events))
    assert matches.empty


def test_off_hours_usb_exfil_misses_outside_window():
    events = [
        _event("device", "2010-06-01 22:00:00", activity="Connect", is_afterhours=True),
        _event("file", "2010-06-01 23:00:00",  # 60 min later (window is 30)
               filename="report.pdf", is_afterhours=True),
    ]
    matches = scan_stream(_stream(events))
    assert matches.empty


def test_sensitive_then_disconnect_fires():
    events = [
        _event("file", "2010-06-01 14:00:00", filename="confidential_payroll.xlsx"),
        _event("device", "2010-06-01 14:03:00", activity="Disconnect"),
    ]
    matches = scan_stream(_stream(events))
    assert "sensitive_then_disconnect" in set(matches["pattern"])


def test_logon_sensitive_logoff_full_chain():
    events = [
        _event("logon", "2010-06-01 14:00:00", activity="Logon"),
        _event("file", "2010-06-01 14:05:00", filename="secret_keys.txt"),
        _event("logon", "2010-06-01 14:10:00", activity="Logoff"),
    ]
    matches = scan_stream(_stream(events))
    assert "logon_sensitive_logoff" in set(matches["pattern"])


def test_rapid_sensitive_burst_three_in_window():
    events = [
        _event("file", "2010-06-01 09:00:00", filename="confidential_a.doc"),
        _event("file", "2010-06-01 09:02:00", filename="payroll_b.xlsx"),
        _event("file", "2010-06-01 09:04:00", filename="patent_c.pdf"),
    ]
    matches = scan_stream(_stream(events))
    assert "rapid_sensitive_burst" in set(matches["pattern"])


def test_empty_stream_returns_empty_df():
    matches = scan_stream(_stream([]))
    assert matches.empty
    # Columns should still be present even when empty
    assert "pattern" in matches.columns


def test_patterns_have_unique_names():
    names = [p.name for p in PATTERNS]
    assert len(names) == len(set(names))
