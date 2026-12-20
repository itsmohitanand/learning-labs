"""Clean dataset construction & validation pipeline for MorningPulse / DeltaDAMModel.

Builds atomic cached parquet datasets inside `data/datasets/`:
  - `morning_pulse_training.parquet` : 53 features + `target_delta_dam` + metadata (all historical days)
  - `mcx_rank1_panel.parquet`        : Rank 1 ELECDMBL L1 Bid/Ask snapshots (same-contract shifts)
  - `training_manifest.json`         : Row counts, date range, null audit, schema checksum

Polars + NumPy ONLY (zero pandas).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from prod.quant.features import build_feature_table
from prod.tech.config import DATA_DIR, IEX_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather

DATASET_DIR = DATA_DIR / "datasets"
TRAINING_DATASET_PATH = DATASET_DIR / "morning_pulse_training.parquet"
LIVE_DATASET_PATH = DATASET_DIR / "morning_pulse_live.parquet"
MCX_PANEL_PATH = DATASET_DIR / "mcx_rank1_panel.parquet"
MANIFEST_PATH = DATASET_DIR / "training_manifest.json"


def build_and_save_training_dataset(
    *,
    iex_dir: Path = IEX_DIR,
    weather_dir: Path = WEATHER_DIR,
    psp_dir: Path = PSP_DIR,
    out_path: Path = TRAINING_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> dict:
    """Build & validate the complete 53-feature training dataset and write atomically to parquet."""
    iex = load_iex_bundle(iex_dir)
    wx = load_psp_weighted_weather(weather_dir, psp_dir)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)

    # Strict quality audit: zero NaN/inf/null in features or target
    X = df.select(feat_cols).to_numpy().astype(np.float64)
    y = df["target_delta_dam"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(X)):
        bad = [c for j, c in enumerate(feat_cols) if not np.all(np.isfinite(X[:, j]))]
        raise ValueError(f"Non-finite values found in feature columns: {bad}")
    if not np.all(np.isfinite(y)):
        raise ValueError("Non-finite values found in target_delta_dam")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(out_path)

    manifest = {
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dataset_path": str(out_path),
        "n_rows": int(df.height),
        "n_features": int(len(feat_cols)),
        "feature_cols": feat_cols,
        "calendar_cols": cal_cols,
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "target_mean": round(float(y.mean()), 2),
        "target_std": round(float(y.std()), 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_live_feature_row(
    trade_date: dt.date | None = None,
    *,
    iex_dir: Path = IEX_DIR,
    weather_dir: Path = WEATHER_DIR,
    psp_dir: Path = PSP_DIR,
) -> tuple[pl.DataFrame, list[str], dt.date]:
    """Build single-day inference features (strictly no future target needed)."""
    iex = load_iex_bundle(iex_dir)
    wx = load_psp_weighted_weather(weather_dir, psp_dir)
    df, feat_cols, _ = build_feature_table(iex, wx, require_target=False)
    if trade_date is None:
        trade_date = df["date"].max()
    row = df.filter(pl.col("date") == trade_date)
    if row.is_empty():
        raise ValueError(f"No feature row available for {trade_date} (latest={df['date'].max()})")
    LIVE_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    row.write_parquet(LIVE_DATASET_PATH)
    return row, feat_cols, trade_date


def build_and_save_mcx_panel(
    *,
    tick_dir: Path = TICK_DIR,
    out_path: Path = MCX_PANEL_PATH,
) -> dict:
    """Build & cache Rank 1 MCX ELECDMBL L1 Bid/Ask panel from `TickData/` zips."""
    panel = load_mcx_rank1_panel(tick_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    panel.write_parquet(tmp)
    tmp.replace(out_path)
    return {
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "panel_path": str(out_path),
        "n_rows": int(panel.height),
        "date_min": str(panel["date"].min()),
        "date_max": str(panel["date"].max()),
    }
