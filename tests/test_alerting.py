"""Tests for the alerting subsystem — log dedup, channels, dispatcher."""
from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from src.alerting.channels import (
    ConsoleChannel, EmailChannel, TelegramChannel, build_channels,
)
from src.alerting.dispatcher import AlertDispatcher, results_to_alerts
from src.alerting.log import Alert, AlertLog


# ---------- log --------------------------------------------------------- #

def test_alert_log_dedup(tmp_path):
    log = AlertLog(db_path=tmp_path / "alerts.db")
    a = Alert(user="U1", day=date(2010, 6, 1), risk_score=92.0,
              threat_level="Critical")

    assert not log.already_sent(a)
    log.mark_sent(a, ["console"])
    assert log.already_sent(a)
    assert log.count() == 1

    # Re-sending replaces but does not duplicate (PRIMARY KEY on user+day).
    log.mark_sent(a, ["console", "email"])
    assert log.count() == 1


def test_alert_log_filter_new(tmp_path):
    log = AlertLog(db_path=tmp_path / "alerts.db")
    a = Alert(user="U1", day=date(2010, 6, 1), risk_score=92.0, threat_level="Critical")
    b = Alert(user="U2", day=date(2010, 6, 1), risk_score=85.0, threat_level="Critical")
    log.mark_sent(a, ["console"])

    new = log.filter_new([a, b])
    assert [x.user for x in new] == ["U2"]


# ---------- channels ---------------------------------------------------- #

def test_console_channel_always_available_and_sends(capsys):
    c = ConsoleChannel()
    assert c.available is True
    ok = c.send(Alert(user="U1", day=date(2010, 6, 1),
                      risk_score=92.0, threat_level="Critical"))
    assert ok is True
    err = capsys.readouterr().err
    assert "U1" in err and "Critical" in err


def test_email_channel_unavailable_without_creds(monkeypatch):
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_TO"):
        monkeypatch.delenv(k, raising=False)
    assert EmailChannel().available is False


def test_telegram_channel_unavailable_without_creds(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert TelegramChannel().available is False


def test_build_channels_skips_unknown(capsys):
    chans = build_channels(["console", "nonsense"])
    assert any(c.name == "console" for c in chans)
    assert all(c.name != "nonsense" for c in chans)
    assert "unknown channel" in capsys.readouterr().err


# ---------- dispatcher -------------------------------------------------- #

def _fake_results() -> pd.DataFrame:
    return pd.DataFrame({
        "user": ["U1", "U2", "U3", "U4"],
        "day": pd.to_datetime(["2010-06-01", "2010-06-02", "2010-06-03", "2010-06-04"]),
        "risk_score": [92.0, 85.0, 50.0, 81.0],
        "threat_level": ["Critical", "Critical", "Medium", "Critical"],
    })


def test_results_to_alerts_filters_below_threshold():
    alerts = results_to_alerts(_fake_results(), threshold=80, lookback_days=0)
    assert {a.user for a in alerts} == {"U1", "U2", "U4"}
    # ordered by risk DESC, day DESC
    assert alerts[0].user == "U1"


def test_dispatcher_dispatch_and_dedup(tmp_path):
    log = AlertLog(db_path=tmp_path / "alerts.db")
    dispatcher = AlertDispatcher(channels=[ConsoleChannel()], log=log)
    alerts = results_to_alerts(_fake_results(), threshold=80, lookback_days=0)

    first = dispatcher.dispatch(alerts)
    assert first["queued"] == 3
    assert first["delivered"] == 3
    assert first["per_channel"]["console"] == 3
    assert log.count() == 3

    # Second dispatch: all 3 already in log, nothing should fire.
    second = dispatcher.dispatch(alerts)
    assert second["queued"] == 0
    assert second["delivered"] == 0


def test_dispatcher_dry_run_does_not_log(tmp_path):
    log = AlertLog(db_path=tmp_path / "alerts.db")
    dispatcher = AlertDispatcher(channels=[ConsoleChannel()], log=log)
    alerts = results_to_alerts(_fake_results(), threshold=80, lookback_days=0)

    summary = dispatcher.dispatch(alerts, dry_run=True)
    assert summary["dry_run"] is True
    assert summary["per_channel"]["console"] == 3
    assert log.count() == 0  # nothing persisted


def test_dispatcher_uses_only_available_channels(tmp_path, monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    log = AlertLog(db_path=tmp_path / "alerts.db")
    dispatcher = AlertDispatcher(
        channels=[ConsoleChannel(), EmailChannel(), TelegramChannel()],
        log=log,
    )
    active = dispatcher.active_channels()
    assert [c.name for c in active] == ["console"]
