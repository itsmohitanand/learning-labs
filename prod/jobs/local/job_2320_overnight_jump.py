"""LOCAL JOB — OvernightJumpXGB Paper Trading (`23:20 IST` entry / `10:00 IST` exit)."""

from __future__ import annotations

import argparse
import json

from prod.tech.oj_runner import close_oj_paper_position, run_oj_evening_cycle, train_and_save_oj_model


def main() -> int:
    ap = argparse.ArgumentParser(description="OvernightJumpXGB paper trading runner")
    ap.add_argument("--train", action="store_true", help="Train and save OvernightJumpXGB model")
    ap.add_argument("--exit-1000", action="store_true", help="Close open paper position at 10:00 IST")
    args = ap.parse_args()

    if args.train:
        p = train_and_save_oj_model()
        print(f"Saved OvernightJumpXGB -> {p}")
    if args.exit_1000:
        res = close_oj_paper_position()
    else:
        res = run_oj_evening_cycle()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
