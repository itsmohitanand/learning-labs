"""LOCAL JOB — Rolling 24h DhanHQ Access Token Renewal."""

from __future__ import annotations

import argparse

from prod.tech.dhan_token import renew_once, run_daemon


def main() -> int:
    ap = argparse.ArgumentParser(description="Rolling 24h DhanHQ token renewal")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--daemon", action="store_true", help="Keep running and renew every --interval-hours")
    ap.add_argument("--interval-hours", type=float, default=22.0)
    args = ap.parse_args()
    if args.daemon:
        run_daemon(dry_run=args.dry_run, interval_hours=args.interval_hours)
    else:
        renew_once(dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
