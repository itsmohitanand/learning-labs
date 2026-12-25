"""LOCAL JOB — WeekGap paper trading (WeekPulse 7-day model vs futures-implied rest-of-month DAM).

  10:05 IST  uv run python -m prod.jobs.local.job_weekgap               # score + paper entry
  23:20 IST  uv run python -m prod.jobs.local.job_weekgap --close       # count holding day / paper exit
Paper only: never places orders. --bid/--ask override the live quote (testing).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from prod.tech.config import PROD_REPORTS_DIR
from prod.tech.notify import notify
from prod.tech.wg_runner import run_wg_close, run_wg_entry


def main() -> int:
    ap = argparse.ArgumentParser(description="WeekGap paper trading")
    ap.add_argument("--close", action="store_true", help="Evening close job (count holding day, exit on the last one)")
    ap.add_argument("--date", type=str, default=None, help="ISO date (default: today)")
    ap.add_argument("--bid", type=float, default=None)
    ap.add_argument("--ask", type=float, default=None)
    args = ap.parse_args()
    d = dt.date.fromisoformat(args.date) if args.date else None
    try:
        res = run_wg_close(d, bid=args.bid, ask=args.ask) if args.close else run_wg_entry(d, bid=args.bid, ask=args.ask)
    except Exception as exc:  # noqa: BLE001  (paper job: record the failure and say so, never crash silently)
        res = {"strategy": "ELECDMBL_WeekGap_Paper", "trade_date": (d or dt.date.today()).isoformat(),
               "status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"[:500]}
        notify(f"WeekGap {'close' if args.close else 'entry'} ERROR: {res['reason']}")
        if not args.close:
            (PROD_REPORTS_DIR / f"wg_signal_{res['trade_date']}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
