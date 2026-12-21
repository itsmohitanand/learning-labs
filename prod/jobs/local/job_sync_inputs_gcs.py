"""LOCAL JOB — Archive all raw model inputs (IEX, Weather, PSP) & orders to GCS."""

from __future__ import annotations

import argparse

from prod.tech.gcs_sync import sync_all_inputs


def main() -> int:
    ap = argparse.ArgumentParser(description="Archive raw model inputs (compressed) to GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed")
    ap.add_argument("--gcs-prefix", default="raw_inputs")
    args = ap.parse_args()
    res = sync_all_inputs(bucket=args.bucket, gcs_prefix=args.gcs_prefix)
    print(f"Synced {res['done']}/{res['total']} raw inputs -> gs://{args.bucket}/{args.gcs_prefix}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
