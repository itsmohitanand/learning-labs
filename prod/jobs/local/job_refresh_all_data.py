"""LOCAL JOB — Incremental IEX + Morning Open-Meteo Weather Refresh -> Parquet + GCS."""

from __future__ import annotations

import argparse

from prod.tech.data_refresh import refresh_all_data


def main() -> int:
    ap = argparse.ArgumentParser(description="Incremental IEX + Open-Meteo refresh -> Parquet + GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed")
    ap.add_argument("--skip-gcs", action="store_true")
    args = ap.parse_args()
    refresh_all_data(bucket=args.bucket, skip_gcs=args.skip_gcs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
