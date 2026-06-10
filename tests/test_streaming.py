"""Tests for the day-by-day simulator."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.streaming.simulator import Simulator, Tick


@pytest.fixture
def fake_results() -> pd.DataFrame:
    return pd.DataFrame({
        "user": ["U1", "U2", "U3", "U1", "U2", "U3"],
        "day": pd.to_datetime([
            "2010-06-01", "2010-06-01", "2010-06-01",
            "2010-06-02", "2010-06-02", "2010-06-02",
        ]),
        "risk_score": [95.0, 50.0, 10.0, 25.0, 85.0, 65.0],
        "threat_level": ["Critical", "Medium", "Low", "Low", "Critical", "High"],
    })


@pytest.fixture
def fake_sequences() -> pd.DataFrame:
    return pd.DataFrame({
        "user": ["U1", "U2"],
        "day": pd.to_datetime(["2010-06-01", "2010-06-02"]),
        "pattern": ["off_hours_usb_exfil", "sensitive_then_disconnect"],
    })


def test_replay_yields_one_tick_per_day(fake_results, fake_sequences):
    sim = Simulator(fake_results, fake_sequences)
    ticks = list(sim.replay())
    assert [t.day for t in ticks] == ["2010-06-01", "2010-06-02"]
    assert all(isinstance(t, Tick) for t in ticks)


def test_tick_counts_match_threat_levels(fake_results, fake_sequences):
    sim = Simulator(fake_results, fake_sequences)
    ticks = list(sim.replay())
    day1, day2 = ticks
    assert day1.critical == 1 and day1.medium == 1 and day1.low == 1
    assert day2.critical == 1 and day2.high == 1 and day2.low == 1
    assert day1.user_days == 3
    assert day2.user_days == 3


def test_tick_includes_sequence_matches(fake_results, fake_sequences):
    sim = Simulator(fake_results, fake_sequences)
    ticks = list(sim.replay())
    assert ticks[0].sequence_matches == 1
    assert ticks[1].sequence_matches == 1


def test_top_alerts_sorted_by_risk(fake_results, fake_sequences):
    sim = Simulator(fake_results, fake_sequences, top_n_per_tick=3)
    ticks = list(sim.replay())
    scores = [a["risk_score"] for a in ticks[0].top_alerts]
    assert scores == sorted(scores, reverse=True)
    assert ticks[0].top_alerts[0]["user"] == "U1"


def test_date_window_filters(fake_results, fake_sequences):
    sim = Simulator(fake_results, fake_sequences)
    ticks = list(sim.replay(start=date(2010, 6, 2)))
    assert [t.day for t in ticks] == ["2010-06-02"]


def test_skip_quiet_days_hides_alert_free_days(fake_results, fake_sequences):
    # Make day 2 quiet (everyone Low).
    fake_results = fake_results.copy()
    fake_results.loc[
        (fake_results["day"] == "2010-06-02"), "threat_level"
    ] = "Low"
    sim = Simulator(fake_results, fake_sequences)
    quiet_ticks = list(sim.replay(skip_quiet_days=True))
    assert [t.day for t in quiet_ticks] == ["2010-06-01"]


def test_invalid_window_raises(fake_results, fake_sequences):
    sim = Simulator(fake_results, fake_sequences)
    with pytest.raises(ValueError, match="after end"):
        list(sim.replay(start=date(2010, 7, 1), end=date(2010, 6, 1)))


def test_simulator_works_without_sequences(fake_results):
    empty = pd.DataFrame(columns=["user", "day", "pattern"])
    sim = Simulator(fake_results, empty)
    ticks = list(sim.replay())
    assert all(t.sequence_matches == 0 for t in ticks)
