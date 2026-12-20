"""Training Job 2: Build & validate cached parquet datasets for training & backtesting.

Usage:
  uv run python -m prod.jobs.training.build_training_dataset
  uv run python -m prod.jobs.training.build_training_dataset --with-mcx
"""

from __future__ import annotations

import argparse
import json

from prod.datasets.builder import build_and_save_mcx_panel, build_and_save_training_dataset


def main() -> int:
    ap = argparse.ArgumentParser(description="Build MorningPulse training & MCX datasets")
    ap.add_argument("--with-mcx", action="store_true", help="Also rebuild cached Rank 1 MCX L1 panel")
    args = ap.parse_args()

    manifest = build_and_save_training_dataset()
    print("Training dataset manifest:")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("feature_cols", "calendar_cols")}, indent=2))

    if args.with_mcx:
        mcx_info = build_and_save_mcx_panel()
        print("MCX Rank 1 panel:")
        print(json.dumps(mcx_info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
