"""Minimal `.env` loader — zero dependencies, runs once per process.

Reads KEY=VALUE lines from <PROJECT_ROOT>/.env if it exists, and copies them
into os.environ unless the variable is already set (env > file). Lines that
start with `#` or are blank are skipped. Surrounding quotes on the value are
stripped. Anything more complex than that, use python-dotenv.
"""
from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def load_dotenv(path: Path | None = None) -> None:
    """Load .env at project root once per process. Safe to call repeatedly."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True

    if path is None:
        path = Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
