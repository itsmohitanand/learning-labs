"""Training Job 1: Download / refresh historical IEX & weather training data."""

from __future__ import annotations

import argparse
import datetime as dt

from prod.tech.data_refresh import download_training_data


def main() -> int:
    ap = argparse.ArgumentParser(description="Download/refresh training data for MorningPulse")
    ap.add_argument("--only", choices=["all", "iex", "weather"], default="all")
    ap.add_argument("--daily-from", default="2022-04-01")
    ap.add_argument("--intraday-from", default="2022-04-01")
    ap.add_argument("--to-date", default=dt.date.today().isoformat())
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return download_training_data(
        only=args.only,
        daily_from=args.daily_from,
        intraday_from=args.intraday_from,
        to_date=args.to_date,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
