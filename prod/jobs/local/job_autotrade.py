"""MorningPulse auto-trader job (rules: prod/tech/autotrade/rules.py).

  python -m prod.jobs.local.job_autotrade morning     # timer, Mon-Fri 09:28 IST
  python -m prod.jobs.local.job_autotrade afternoon   # timer, Mon-Fri 13:00 IST (DAM15)
  python -m prod.jobs.local.job_autotrade evening     # timer, Mon-Fri 23:00 IST
  python -m prod.jobs.local.job_autotrade status      # state file, Dhan position, IP check and token
  python -m prod.jobs.local.job_autotrade adopt --entry-date 2026-12-24 --entry-px 5951
        # hand an open Dhan position to the auto-trader; it exits it like its own trade from the next open day
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

from prod.tech.autotrade import daily, state
from prod.tech.autotrade.rules import Position
from prod.tech.dhan_token import hours_until_expiry
from prod.tech.excom import DhanExCom


def main() -> int:
    ap = argparse.ArgumentParser(description="MorningPulse auto-trader")
    ap.add_argument("command", choices=["morning", "afternoon", "evening", "status", "adopt"])
    ap.add_argument("--entry-date", help="adopt: the day the position was opened (YYYY-MM-DD)")
    ap.add_argument("--entry-px", type=float, help="adopt: the entry price (₹/MWh)")
    args = ap.parse_args()

    if args.command in ("morning", "afternoon", "evening"):
        print(daily.run(args.command))
        return 0

    ex = DhanExCom()
    if args.command == "status":
        pos = state.load_position()
        print(json.dumps({
            "state": dataclasses.asdict(pos) if pos else None,
            "dhan_positions": [{k: p.get(k) for k in ("tradingSymbol", "securityId", "netQty")} for p in ex.get_positions()],
            "orders_allowed": ex.orders_allowed(),
            "token_hours_left": round(hours_until_expiry(os.environ.get("DHAN_ACCESS_TOKEN", "")) or 0, 1),
        }, indent=2))
        return 0

    # adopt
    if not (args.entry_date and args.entry_px):
        ap.error("adopt needs --entry-date and --entry-px")
    open_pos = [p for p in ex.get_positions() if int(p.get("netQty", 0)) != 0]
    if len(open_pos) != 1:
        ap.error(f"adopt needs exactly one open ELECDMBL position at Dhan, found {len(open_pos)}")
    p = open_pos[0]
    meta = ex._validate_security(str(p["securityId"]))
    net = int(p["netQty"])
    pos = Position(side=1 if net > 0 else -1, lots=abs(net), security_id=str(p["securityId"]),
                      symbol=meta["trading_symbol"], expiry=meta["expiry"][:10], entry_date=args.entry_date,
                      entry_px=args.entry_px, hold_through=args.entry_date)
    state.save_position(pos)
    state.log("ADOPTED", position=dataclasses.asdict(pos))
    print(f"Adopted: {pos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
