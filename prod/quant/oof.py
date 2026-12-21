"""Walk-forward OOF prediction table + dashboard scatter export.

The single source of the dashboard's "Predicted vs Actual ΔDAM" history:
  - `oof_prediction_frame(wf)`  -> per-day μ / sd / p_win / quantiles / y_true from `run_stage2_oof`
  - `write_oof_outputs(pred)`   -> data/mcx/oof_predictions_<freq>.parquet + prod/dashboard/oof_scatter.json

`y_true` is ΔDAM(d) = MCP(d+1) − MCP(d); `tr` mirrors MorningPulse's `|μ|·p_win ≥ 190` entry rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from prod.tech.config import MCX_CACHE_DIR, REPO_ROOT

DASHBOARD_SCATTER_PATH = REPO_ROOT / "prod" / "dashboard" / "oof_scatter.json"
TRADE_THRESHOLD = 190.0


def oof_prediction_frame(wf: dict) -> pl.DataFrame:
    """Summarise the 50/50 Raw + Rank-Gauss CFM sample matrix into one row per OOF day."""
    S = wf["S_mix"]
    p_pos = (S > 0.0).mean(axis=1)
    q = np.quantile(S, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
    return pl.DataFrame({
        "date": wf["dates"],
        "y_true": wf["y_true"],
        "mu": S.mean(axis=1),
        "sd": S.std(axis=1),
        "p_pos": p_pos,
        "p_win": np.maximum(p_pos, 1.0 - p_pos),
        "p10": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p90": q[4],
    }).sort("date")


def write_oof_outputs(
    pred: pl.DataFrame,
    freq: str,
    *,
    parquet_dir: Path = MCX_CACHE_DIR,
    scatter_path: Path = DASHBOARD_SCATTER_PATH,
) -> tuple[Path, Path]:
    """Persist the full OOF table (parquet) and the compact dashboard scatter (JSON, atomic writes)."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    pq_path = parquet_dir / f"oof_predictions_{freq}.parquet"
    tmp_pq = pq_path.with_suffix(".parquet.tmp")
    pred.write_parquet(tmp_pq)
    tmp_pq.replace(pq_path)

    pts = pred.select(
        pl.col("date").cast(pl.String).alias("d"),
        pl.col("mu").round(1).alias("p"),
        pl.col("y_true").round(1).alias("a"),
        ((pl.col("mu").abs() * pl.col("p_win")) >= TRADE_THRESHOLD).alias("tr"),
    ).to_dicts()
    tmp_js = scatter_path.with_suffix(".json.tmp")
    tmp_js.write_text(json.dumps(pts, separators=(",", ":")), encoding="utf-8")
    tmp_js.replace(scatter_path)
    return pq_path, scatter_path
