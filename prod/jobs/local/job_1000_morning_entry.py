"""MorningPulse signal (timer Mon-Fri 09:10 IST, retries to 09:26): writes data/prod_runs/signal_<date>.json.

Never trades: prod/jobs/local/job_autotrade.py reads the file at 09:28.
  uv run python -m prod.jobs.local.job_1000_morning_entry
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from prod.tech.runner import run_daily_cycle


def main() -> int:
    ap = argparse.ArgumentParser(description="MorningPulse signal")
    ap.add_argument("--date", type=str, default=None, help="ISO date YYYY-MM-DD (default: today)")
    ap.add_argument("--dry-run", action="store_true", help="Kept for old callers; the signal never trades")
    ap.add_argument("--ticker", type=str, default=None, help="Contract ticker (default: delivery-month contract)")
    ap.add_argument("--in-deliv", action="store_true", default=None, help="Override auto delivery-month check")
    args = ap.parse_args()

    td = dt.date.fromisoformat(args.date) if args.date else None
    rep = run_daily_cycle(td, ticker=args.ticker, in_delivery_month=args.in_deliv)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
