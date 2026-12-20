"""Training Job 1: Download / refresh historical IEX & weather training data.

Reuses the verified scrapers under `analysis/scripts/` (stdlib HTTP/RSC, zero anti-bot bypass):
  - IEX DAM (daily + 15-min)
  - IEX RTM (daily + 15-min) + GDAM
  - Open-Meteo `previous-runs` archived forecasts (with polite 1.0s delay)

Usage:
  uv run python -m prod.jobs.training.download_training_data --dry-run
  uv run python -m prod.jobs.training.download_training_data --only iex --to-date 2026-12-21
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

from prod.tech.config import IEX_DIR, REPO_ROOT

SCRAPERS_DIR = REPO_ROOT / "analysis" / "scripts"


def _run(cmd: list[str], dry_run: bool) -> int:
    print(f"  $ {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Download/refresh training data for MorningPulse")
    ap.add_argument("--only", choices=["all", "iex", "weather"], default="all")
    ap.add_argument("--daily-from", default="2022-04-01")
    ap.add_argument("--intraday-from", default="2022-04-01")
    ap.add_argument("--to-date", default=dt.date.today().isoformat())
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    rc = 0
    if args.only in ("all", "iex"):
        print("[1/2] Refreshing IEX DAM (daily + 15-min)...", flush=True)
        rc |= _run([
            py, str(SCRAPERS_DIR / "fetch_iex_dam.py"),
            "--mode", "all",
            "--daily-from", args.daily_from,
            "--intraday-from", args.intraday_from,
            "--to-date", args.to_date,
            "--out-dir", str(IEX_DIR),
            "--delay", "1.0",
        ], args.dry_run)
        print("[2/2] Refreshing IEX RTM (daily + 15-min) & GDAM...", flush=True)
        rc |= _run([
            py, str(SCRAPERS_DIR / "fetch_iex_segments.py"),
            "--segments", "rtm", "gdam", "rtm_15min",
            "--daily-from", args.daily_from,
            "--intraday-from", args.intraday_from,
            "--to-date", args.to_date,
            "--out-dir", str(IEX_DIR),
            "--delay", "0.5",
        ], args.dry_run)

    if args.only in ("all", "weather"):
        print("[weather] Refreshing Open-Meteo previous-runs forecasts...", flush=True)
        wx_script = SCRAPERS_DIR / "fetch_openmeteo_prevruns.py"
        if wx_script.exists():
            rc |= _run([py, str(wx_script)], args.dry_run)
        else:
            print(f"  Missing {wx_script}", flush=True)
            rc = 1

    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
