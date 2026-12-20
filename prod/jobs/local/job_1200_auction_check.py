"""LOCAL JOB — 12:00 IST: DAM auction-close health check & adverse-flow scratch monitor.

At 12:00 IST, the IEX DAM gate closes and the informed 11:30-11:50 IST flow has printed.
If MorningPulse opened a position at 10:00 IST and MCX moved > ₹10/MWh AGAINST the trade
between 10:00 and 12:00 IST, logs an explicit SCRATCH_ALERT for discretionary/auto exit.

Usage (Mon-Fri 12:00 IST):
  uv run python -m prod.jobs.local.job_1200_auction_check --entry-px 6000 --px-1200 5986 --side LONG
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from prod.tech.config import PROD_REPORTS_DIR

ADVERSE_SCRATCH_RS_MWH = 10.0


def check_adverse_flow(entry_px: float, px_1200: float, side: str) -> dict:
    sgn = 1 if side.upper() == "LONG" else -1
    move = sgn * (px_1200 - entry_px)
    scratch = move <= -ADVERSE_SCRATCH_RS_MWH
    return {
        "checked_at": dt.datetime.now().isoformat(timespec="seconds"),
        "side": side.upper(),
        "entry_px": entry_px,
        "px_1200": px_1200,
        "signed_move_rs_mwh": round(move, 2),
        "threshold_rs_mwh": -ADVERSE_SCRATCH_RS_MWH,
        "action": "SCRATCH_ALERT" if scratch else "HOLD_TO_CLOSE_T1",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="12:00 IST local job — auction-close adverse-flow check")
    ap.add_argument("--date", type=str, default=dt.date.today().isoformat())
    ap.add_argument("--entry-px", type=float, default=None, help="10:00 IST entry price (₹/MWh)")
    ap.add_argument("--px-1200", type=float, default=None, help="12:00 IST mid price (₹/MWh)")
    ap.add_argument("--side", choices=["LONG", "SHORT"], default=None)
    args = ap.parse_args()

    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.entry_px is not None and args.px_1200 is not None and args.side:
        out = check_adverse_flow(args.entry_px, args.px_1200, args.side)
    else:
        sig_path = PROD_REPORTS_DIR / f"signal_{args.date}.json"
        sig_info = json.loads(sig_path.read_text(encoding="utf-8")) if sig_path.exists() else None
        out = {
            "checked_at": dt.datetime.now().isoformat(timespec="seconds"),
            "date": args.date,
            "action": "NO_LIVE_QUOTE_PROVIDED",
            "morning_signal": sig_info,
        }
    out_path = PROD_REPORTS_DIR / f"check1200_{args.date}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
