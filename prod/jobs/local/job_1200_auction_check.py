"""LOCAL JOB — 12:00 IST: DAM auction-close health check & adverse-flow scratch monitor."""

from __future__ import annotations

import argparse
import datetime as dt
import json

from prod.tech.runner import run_auction_check


def main() -> int:
    ap = argparse.ArgumentParser(description="12:00 IST local job — auction-close adverse-flow check")
    ap.add_argument("--date", type=str, default=dt.date.today().isoformat())
    ap.add_argument("--entry-px", type=float, default=None, help="10:00 IST entry price (₹/MWh)")
    ap.add_argument("--px-1200", type=float, default=None, help="12:00 IST mid price (₹/MWh)")
    ap.add_argument("--side", choices=["LONG", "SHORT"], default=None)
    args = ap.parse_args()
    out = run_auction_check(date_str=args.date, entry_px=args.entry_px, px_1200=args.px_1200, side=args.side)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
