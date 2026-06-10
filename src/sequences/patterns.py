"""Declarative suspicious-sequence patterns.

Each pattern is a tuple of step predicates evaluated against a sliding window
of one user's chronologically sorted events. A match means every step fires
in order within `window_minutes`. We deliberately keep this rule-based and
inspectable — sequence detection is a security control, not a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

# An event is a dict with keys: source, day, ts, pc, activity, filename, ...
# The predicates only assume the keys they need.

Predicate = Callable[[dict], bool]


@dataclass(frozen=True)
class Pattern:
    name: str
    description: str
    steps: tuple[Predicate, ...]
    window_minutes: int
    severity_boost: int
    require_after_hours: bool = False
    require_same_pc: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)


# ---------- step predicates ---------------------------------------------- #

def _is(source: str, **kw) -> Predicate:
    def pred(ev: dict) -> bool:
        if ev.get("source") != source:
            return False
        for k, v in kw.items():
            if ev.get(k) != v:
                return False
        return True
    return pred


def _sensitive_file() -> Predicate:
    keywords = ("confidential", "secret", "password", "salary",
                "payroll", "finance", "credential", "patent",
                "merger", "ssn", "proprietary")
    def pred(ev: dict) -> bool:
        if ev.get("source") != "file":
            return False
        name = (ev.get("filename") or "").lower()
        return any(k in name for k in keywords)
    return pred


def _device_connect() -> Predicate:
    return _is("device", activity="Connect")


def _device_disconnect() -> Predicate:
    return _is("device", activity="Disconnect")


def _file_any() -> Predicate:
    return _is("file")


def _logon() -> Predicate:
    return _is("logon", activity="Logon")


def _logoff() -> Predicate:
    return _is("logon", activity="Logoff")


# ---------- patterns ----------------------------------------------------- #

PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        # Broad pattern — fires whenever after-hours OT touches a USB. Kept at
        # a low boost so it nudges rather than dominates; high-severity patterns
        # below carry the real weight.
        name="off_hours_usb_exfil",
        description="After-hours USB connect followed by file activity on the same PC.",
        steps=(_device_connect(), _file_any()),
        window_minutes=30,
        severity_boost=4,
        require_after_hours=True,
        require_same_pc=True,
        tags=("usb", "exfil"),
    ),
    Pattern(
        name="sensitive_then_disconnect",
        description="Sensitive-file access immediately followed by USB disconnect.",
        steps=(_sensitive_file(), _device_disconnect()),
        window_minutes=10,
        severity_boost=20,
        require_same_pc=True,
        tags=("sensitive", "usb"),
    ),
    Pattern(
        name="after_hours_logon_sensitive",
        description="Logon outside office hours followed by sensitive-file access within 30 minutes.",
        steps=(_logon(), _sensitive_file()),
        window_minutes=30,
        severity_boost=12,
        require_after_hours=True,
        require_same_pc=True,
        tags=("after-hours", "sensitive"),
    ),
    Pattern(
        name="logon_sensitive_logoff",
        description="Logon -> sensitive file -> logoff in under 20 minutes (smash-and-grab).",
        steps=(_logon(), _sensitive_file(), _logoff()),
        window_minutes=20,
        severity_boost=18,
        require_same_pc=True,
        tags=("smash-and-grab", "sensitive"),
    ),
    Pattern(
        name="rapid_sensitive_burst",
        description="Three or more distinct sensitive files touched within 5 minutes.",
        steps=(_sensitive_file(), _sensitive_file(), _sensitive_file()),
        window_minutes=5,
        severity_boost=15,
        require_same_pc=False,
        tags=("burst", "sensitive"),
    ),
)
