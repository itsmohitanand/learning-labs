"""LOCAL JOB — 14:00 IST: Refresh printed IEX DAM/RTM/GDAM, score blind forecast & log S1 drift."""

from __future__ import annotations

import argparse
import json

from prod.tech.runner import run_dam_refresh


def main() -> int:
    ap = argparse.ArgumentParser(description="14:00 IST local job — refresh DAM & score blind predictions")
    ap.add_argument("--fetch", action="store_true", help="Pull latest 3 days of IEX DAM/RTM/GDAM")
    args = ap.parse_args()
    rc, report = run_dam_refresh(fetch=args.fetch)
    print(json.dumps(report, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
