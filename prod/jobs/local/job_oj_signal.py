"""OvernightJump signal (timer Mon-Fri 23:05 IST): writes data/prod_runs/oj_signal_<date>.json; never trades.

  uv run python -m prod.jobs.local.job_oj_signal
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from prod.tech.oj_runner import run_oj_signal


def main() -> int:
    ap = argparse.ArgumentParser(description="OvernightJump signal")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    args = ap.parse_args()
    print(json.dumps(run_oj_signal(dt.date.fromisoformat(args.date) if args.date else None), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
