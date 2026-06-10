"""Insider-threat alert delivery — STEP 9 entry point.

Reads data/processed/results.parquet, finds new user-days above the alert
threshold (default 80 = Critical), dedupes against the SQLite alert log,
and sends through every channel whose config is present in the env.

Channels:
    console     - always on; prints to stderr
    email       - SMTP_HOST + SMTP_USER + SMTP_PASSWORD + ALERT_EMAIL_TO
    telegram    - TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
    desktop     - Windows toast notification

Flags:
    --dry-run     simulate delivery; nothing actually sent or logged
    --reset       wipe the alert log first (useful for redemos)
    --threshold N override settings.ALERT_THRESHOLD
    --max N       cap alerts dispatched in this run
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from src.alerting.dispatcher import AlertDispatcher, results_to_alerts
from src.alerting.log import AlertLog
from src.config import settings


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true",
                   help="simulate; do not deliver or log")
    p.add_argument("--reset", action="store_true",
                   help="wipe alert log before scanning (use for redemos)")
    p.add_argument("--threshold", type=float, default=None,
                   help=f"risk-score cutoff (default {settings.ALERT_THRESHOLD})")
    p.add_argument("--max", type=int, default=None,
                   help=f"cap alerts per run (default {settings.ALERT_MAX_PER_RUN})")
    p.add_argument("--lookback", type=int, default=None,
                   help=f"days to scan from most recent (default {settings.ALERT_LOOKBACK_DAYS})")
    args = p.parse_args()

    print("=" * 70)
    print("INSIDER THREAT ALERTING")
    print("=" * 70)

    results_path = settings.PROCESSED_DIR / "results.parquet"
    if not results_path.exists():
        print(f"[ERROR] {results_path} not found. Run train.py first.")
        return 1
    results = pd.read_parquet(results_path)
    print(f"  Loaded {len(results):,} scored user-days")

    if args.reset:
        AlertLog().reset()
        print("  Alert log wiped (--reset).")

    alerts = results_to_alerts(
        results, threshold=args.threshold, lookback_days=args.lookback,
    )
    print(f"  Candidates above threshold {args.threshold or settings.ALERT_THRESHOLD}: "
          f"{len(alerts):,}")

    dispatcher = AlertDispatcher()
    active = dispatcher.active_channels()
    print(f"  Active channels: {[c.name for c in active] or '(none — set creds in .env)'}")

    summary = dispatcher.dispatch(alerts, max_per_run=args.max, dry_run=args.dry_run)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(json.dumps(summary, indent=2))
    log = AlertLog()
    print(f"\n  Alert log: {log.db_path}  ({log.count():,} total rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
