"""LOCAL JOB — Rolling 24h DhanHQ Access Token Renewal."""

from __future__ import annotations

import argparse

from prod.tech.dhan_token import renew_once, run_daemon


def main() -> int:
    ap = argparse.ArgumentParser(description="Rolling 24h DhanHQ token renewal")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--daemon", action="store_true", help="Keep running; check every --check-minutes")
    ap.add_argument("--check-minutes", type=float, default=15.0)
    ap.add_argument("--min-remaining-hours", type=float, default=6.0, help="Renew when this little lifetime is left")
    args = ap.parse_args()
    if args.daemon:
        run_daemon(dry_run=args.dry_run, check_minutes=args.check_minutes, min_remaining_hours=args.min_remaining_hours)
    else:
        renew_once(dry_run=args.dry_run, min_remaining_hours=args.min_remaining_hours)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
