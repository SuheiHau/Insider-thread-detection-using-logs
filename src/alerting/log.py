"""SQLite-backed alert log. Prevents the same (user, day) from firing twice."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Iterable

from src.config import settings


@dataclass
class Alert:
    user: str
    day: date
    risk_score: float
    threat_level: str
    reason: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.user, self.day.isoformat())


_SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    user         TEXT NOT NULL,
    day          TEXT NOT NULL,
    risk_score   REAL NOT NULL,
    threat_level TEXT NOT NULL,
    reason       TEXT,
    channels     TEXT NOT NULL,
    sent_at      TEXT NOT NULL,
    PRIMARY KEY (user, day)
);
CREATE INDEX IF NOT EXISTS idx_alerts_sent_at ON alerts(sent_at);
CREATE INDEX IF NOT EXISTS idx_alerts_threat ON alerts(threat_level);
"""


class AlertLog:
    """Thin SQLite wrapper. One row per (user, day) — re-sends are blocked by PK."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path) if db_path else settings.ALERT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def already_sent(self, alert: Alert) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM alerts WHERE user=? AND day=?", alert.key
            ).fetchone()
        return row is not None

    def filter_new(self, alerts: Iterable[Alert]) -> list[Alert]:
        """Return the subset of alerts not already in the log (single SQL round-trip)."""
        alerts = list(alerts)
        if not alerts:
            return []
        with self._conn() as conn:
            sent = {
                (u, d) for (u, d) in conn.execute(
                    "SELECT user, day FROM alerts"
                ).fetchall()
            }
        return [a for a in alerts if a.key not in sent]

    def mark_sent(self, alert: Alert, channels: list[str]) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO alerts "
                "(user, day, risk_score, threat_level, reason, channels, sent_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    alert.user,
                    alert.day.isoformat(),
                    float(alert.risk_score),
                    alert.threat_level,
                    alert.reason,
                    ",".join(channels),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )

    def recent(self, limit: int = 100) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT user, day, risk_score, threat_level, reason, channels, sent_at "
                "FROM alerts ORDER BY sent_at DESC LIMIT ?", (limit,),
            ).fetchall()
        return [
            {
                "user": u, "day": d, "risk_score": r, "threat_level": t,
                "reason": rs, "channels": ch.split(",") if ch else [],
                "sent_at": s,
            }
            for (u, d, r, t, rs, ch, s) in rows
        ]

    def count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]

    def reset(self) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM alerts")
