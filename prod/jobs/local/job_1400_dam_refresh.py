"""LOCAL JOB — 14:00 IST: Refresh printed IEX DAM/RTM/GDAM, score blind forecast & log S1 drift.

Runs after official IEX DAM results are published:
  1. Optionally pulls the latest 2 days of IEX DAM/RTM/GDAM (`--fetch`).
  2. Scores yesterday's blind `MorningPulse` prediction (`signal_<prev>.json`) against actual ΔDAM.
  3. Prints informational Strategy 1 (D-1 DAM Drift) alert if |DAM(t+1) - DAM(t)| >= ₹300/MWh.

Usage (Mon-Fri 14:00 IST):
  uv run python -m prod.jobs.local.job_1400_dam_refresh
  uv run python -m prod.jobs.local.job_1400_dam_refresh --fetch
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys

import polars as pl

from prod.tech.config import IEX_DIR, PROD_REPORTS_DIR, REPO_ROOT

S1_THRESHOLD_RS_MWH = 300.0


def main() -> int:
    ap = argparse.ArgumentParser(description="14:00 IST local job — refresh DAM & score blind predictions")
    ap.add_argument("--fetch", action="store_true", help="Pull latest 3 days of IEX DAM/RTM/GDAM")
    args = ap.parse_args()

    today = dt.date.today()
    if args.fetch:
        d_from = (today - dt.timedelta(days=3)).isoformat()
        d_to = (today + dt.timedelta(days=1)).isoformat()
        subprocess.run([
            sys.executable, "-m", "prod.jobs.training.download_training_data",
            "--only", "iex", "--daily-from", d_from, "--intraday-from", d_from, "--to-date", d_to,
        ], cwd=str(REPO_ROOT), check=False)

    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    if dam.height < 2:
        print("Insufficient DAM rows.")
        return 1
    d_prev, p_prev = dam["date"][-2], float(dam["mcp_rs_mwh"][-2])
    d_last, p_last = dam["date"][-1], float(dam["mcp_rs_mwh"][-1])
    ddam = p_last - p_prev

    # Score blind MorningPulse signal saved on d_prev (if present)
    sig_path = PROD_REPORTS_DIR / f"signal_{d_prev.isoformat()}.json"
    score_info = None
    if sig_path.exists():
        sig = json.loads(sig_path.read_text(encoding="utf-8"))
        mu = sig.get("mu_rs_mwh")
        if mu is not None:
            score_info = {
                "forecast_date": d_prev.isoformat(),
                "pred_mu": mu,
                "actual_ddam": round(ddam, 1),
                "error_rs_mwh": round(ddam - float(mu), 1),
                "dir_correct": (ddam > 0) == (float(mu) > 0),
            }

    s1_side = "LONG" if ddam >= S1_THRESHOLD_RS_MWH else ("SHORT" if ddam <= -S1_THRESHOLD_RS_MWH else "FLAT")
    report = {
        "ran_at": dt.datetime.now().isoformat(timespec="seconds"),
        "latest_dam_date": d_last.isoformat(),
        "prev_dam_rs_mwh": round(p_prev, 1),
        "latest_dam_rs_mwh": round(p_last, 1),
        "delta_dam_rs_mwh": round(ddam, 1),
        "morning_pulse_score": score_info,
        "info_s1_d1_drift_signal": f"{s1_side} (|ΔDAM|={abs(ddam):.0f} vs ₹{S1_THRESHOLD_RS_MWH:.0f})",
    }
    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PROD_REPORTS_DIR / f"dam1400_{today.isoformat()}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
