"""LOCAL JOB — Log live ELECDMBL fills + PnL snapshot from DhanHQ (read-only).

Writes data/prod_runs/live_trades.parquet and appends data/prod_runs/live_pnl_snapshots.jsonl.

Usage:
  uv run python -m prod.jobs.local.job_log_live_pnl
"""

from __future__ import annotations

import argparse
import json

from prod.tech.pnl_log import snapshot_live_pnl


def main() -> int:
    ap = argparse.ArgumentParser(description="Log live ELECDMBL trades & PnL snapshot")
    ap.parse_args()
    print(json.dumps(snapshot_live_pnl(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
