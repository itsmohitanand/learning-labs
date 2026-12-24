"""LOCAL JOB — Log live ELECDMBL fills + PnL snapshot from DhanHQ (read-only), then mirror to GCS.

Writes data/prod_runs/live_trades.parquet, appends data/prod_runs/live_pnl_snapshots.jsonl, and (with --gcs)
uploads those plus signal / strategy-state files to gs://<bucket>/prod_runs/. Runs every 15 min on Hetzner
(mcx-pnl-log.timer). The upload runs even if the Dhan call fails, so the last good files are always in GCS.

Usage:
  uv run python -m prod.jobs.local.job_log_live_pnl [--gcs] [--bucket learning-labs-mcx-feed]
"""

from __future__ import annotations

import argparse
import json

from prod.tech.pnl_log import snapshot_live_pnl


def main() -> int:
    ap = argparse.ArgumentParser(description="Log live ELECDMBL trades & PnL snapshot")
    ap.add_argument("--gcs", action="store_true", help="Mirror data/prod_runs/ trade, PnL and state files to GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed")
    args = ap.parse_args()
    rc = 0
    try:
        print(json.dumps(snapshot_live_pnl(), indent=2), flush=True)
    except Exception as exc:
        print(f"PnL snapshot failed: {exc}", flush=True)
        rc = 1
    if args.gcs:
        from prod.tech.gcs_sync import sync_prod_runs

        print(json.dumps(sync_prod_runs(bucket=args.bucket)), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
