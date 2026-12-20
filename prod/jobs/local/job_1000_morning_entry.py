"""LOCAL JOB — 10:00 IST: MorningPulse entry decision & paper/live execution.

Checklist:
  1. Verifies IEX RTM(t, 00:00-09:00 IST) has all 36 blocks cleared (fail-closed!).
  2. Builds today's 53-feature row via `prod.datasets.builder.build_live_feature_row`.
  3. Loads `data/models/morning_pulse/latest.pkl` (`DeltaDAMModel` 50/50 mixture).
  4. Evaluates `MorningPulse` (`|μ| · P(win) >= 190`, delivery month Rank 1, flat check).
  5. Writes audit JSON to `data/prod_runs/signal_YYYY-MM-DD.json`.

Usage (Mon-Fri 10:00 IST):
  uv run python -m prod.jobs.local.job_1000_morning_entry --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from prod.tech.runner import run_daily_cycle


def main() -> int:
    ap = argparse.ArgumentParser(description="10:00 IST local job — MorningPulse entry signal")
    ap.add_argument("--date", type=str, default=None, help="ISO date YYYY-MM-DD (default: today)")
    ap.add_argument("--dry-run", action="store_true", help="Score only, do not submit orders")
    ap.add_argument("--ticker", type=str, default=None, help="Active Rank 1 contract ticker (auto-checks delivery month)")
    ap.add_argument("--bid", type=float, default=None, help="Live L1 Bid price (₹/MWh)")
    ap.add_argument("--ask", type=float, default=None, help="Live L1 Ask price (₹/MWh)")
    ap.add_argument("--in-deliv", action="store_true", default=None, help="Override auto delivery-month check")
    args = ap.parse_args()

    td = dt.date.fromisoformat(args.date) if args.date else None
    rep = run_daily_cycle(
        td,
        dry_run=args.dry_run,
        bid_px=args.bid,
        ask_px=args.ask,
        ticker=args.ticker,
        in_delivery_month=args.in_deliv,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
