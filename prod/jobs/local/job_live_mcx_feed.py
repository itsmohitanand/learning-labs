"""LOCAL JOB — Real-time DhanHQ MarketFeed -> Parquet + GCS."""

from __future__ import annotations

import argparse

from prod.tech.live_feed import run_live_feed


def main() -> int:
    ap = argparse.ArgumentParser(description="Live MCX ELECDMBL Full-depth recorder -> Parquet + GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed", help="GCS bucket name")
    ap.add_argument("--gcs-prefix", default="mcx/live_feed", help="GCS key prefix")
    ap.add_argument("--sync-interval-sec", type=float, default=300.0, help="Parquet compact + GCS upload interval")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Optional test stop after N seconds (0 = until 23:55 IST)")
    args = ap.parse_args()
    return run_live_feed(
        bucket=args.bucket,
        gcs_prefix=args.gcs_prefix,
        sync_interval_sec=args.sync_interval_sec,
        max_seconds=args.max_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
