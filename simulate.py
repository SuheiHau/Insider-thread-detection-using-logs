"""Real-time SIEM simulation — STEP 10d.

Replays the scored CERT timeline day-by-day so you can watch alerts arrive
as if the system were live. Reads `data/processed/results.parquet` and
`data/processed/sequences.parquet`; does not re-train.

Examples:
    # Replay everything as fast as possible
    python simulate.py

    # Live-ish playback, 0.3s between days
    python simulate.py --delay 0.3

    # Only the first half of 2011
    python simulate.py --from 2011-01-01 --to 2011-06-30 --delay 0.2

    # Skip days with no High/Critical alerts (useful for demos)
    python simulate.py --skip-quiet
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

from src.streaming.simulator import Simulator


def _color(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def _format_tick(tick) -> str:
    parts = [
        _color(f"[{tick.day}]", "36"),
        f"users {tick.user_days:>3}",
        _color(f"crit {tick.critical:>3}", "31") if tick.critical else f"crit   0",
        _color(f"high {tick.high:>3}", "33") if tick.high else f"high   0",
        f"seq {tick.sequence_matches:>3}",
    ]
    if tick.top_alerts:
        top = tick.top_alerts[0]
        parts.append(f"| top: {top['user']:8s} {top['risk_score']:>5.1f} ({top['threat_level']})")
    return "  ".join(parts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from", dest="start", type=date.fromisoformat, default=None,
                   help="start date YYYY-MM-DD (default: dataset start)")
    p.add_argument("--to", dest="end", type=date.fromisoformat, default=None,
                   help="end date YYYY-MM-DD (default: dataset end)")
    p.add_argument("--delay", type=float, default=0.0,
                   help="seconds between days (default 0 = as fast as possible)")
    p.add_argument("--skip-quiet", action="store_true",
                   help="skip days with no High or Critical alerts")
    p.add_argument("--top-n", type=int, default=5,
                   help="top-N alerts to surface per day (default 5)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    print("=" * 78)
    print("INSIDER THREAT — REAL-TIME REPLAY")
    print("=" * 78)
    print(f"  Window:      {args.start or 'dataset start'}  ->  {args.end or 'dataset end'}")
    print(f"  Delay:       {args.delay}s per day")
    print(f"  Skip quiet:  {args.skip_quiet}")
    print("=" * 78)

    sim = Simulator(top_n_per_tick=args.top_n)
    total_critical, total_high, total_seq, days = 0, 0, 0, 0
    try:
        for tick in sim.replay(args.start, args.end,
                               delay_seconds=args.delay,
                               skip_quiet_days=args.skip_quiet):
            print(_format_tick(tick))
            total_critical += tick.critical
            total_high += tick.high
            total_seq += tick.sequence_matches
            days += 1
    except KeyboardInterrupt:
        print("\n[ interrupted ]")

    print("=" * 78)
    print(f"  Days replayed: {days:,}")
    print(f"  Critical alerts seen: {total_critical:,}")
    print(f"  High alerts seen:     {total_high:,}")
    print(f"  Sequence matches:     {total_seq:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
