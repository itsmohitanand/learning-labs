"""Month-aligned production DeltaDAMModel.

The model used during calendar month M is fitted only on days strictly before the 1st of M —
the same training window as the monthly walk-forward fold for M (`iter_folds(..., "monthly")`),
so live predictions in M are made exactly like the OOF predictions the strategy was validated on.

Artifacts: prod_models/morning_pulse_monthly_<YYYY-MM>.pkl, with `latest.pkl` -> current month (symlink swap,
never written through the link).
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import polars as pl

from prod.quant.models import DeltaDAMConfig, DeltaDAMModel
from prod.quant.walkforward import fit_production_model
from prod.tech.config import MODEL_ARTIFACT_DIR

MAX_S1_GAP_DAYS = 3  # Stage-1 OOF must reach (almost) the day before the cutoff


def month_start(d: dt.date) -> dt.date:
    return d.replace(day=1)


def month_label(d: dt.date) -> str:
    return f"{d.year}-{d.month:02d}"


def train_month_aligned_model(
    df: pl.DataFrame,
    s1: pl.DataFrame,
    feat_cols: list[str],
    cfg: DeltaDAMConfig,
    month: dt.date,
    *,
    horizon_days: int = 1,
) -> DeltaDAMModel:
    """Fit DeltaDAMCFM on rows whose target is known before the 1st of `month` (feature table + monthly Stage-1 OOF).

    `horizon_days` as in `iter_folds`: a row dated d is used iff d + horizon_days - 1 < cutoff (1 = d < cutoff).
    """
    cutoff = month_start(month)
    last_ok = cutoff - dt.timedelta(days=horizon_days - 1)
    df_tr = df.filter(pl.col("date") < last_ok)
    s1_tr = s1.filter(pl.col("date") < last_ok)
    if df_tr.is_empty() or s1_tr.is_empty():
        raise ValueError(f"No training rows before {cutoff}")
    s1_last = s1_tr["date"].max()
    if (last_ok - s1_last).days > MAX_S1_GAP_DAYS:
        raise ValueError(
            f"Stage-1 OOF ends {s1_last}, too far before cutoff {cutoff}; recompute it (drop --use-cached-s1)"
        )
    model = fit_production_model(df_tr, s1_tr, feat_cols, cfg)
    model.meta = {
        "month": month_label(cutoff),
        "cutoff_exclusive": cutoff.isoformat(),
        "trained_through": df_tr["date"].max().isoformat(),
        "stage1_through": s1_last.isoformat(),
        "n_rows": df_tr.height,
        "fold_freq": "monthly",
        "horizon_days": horizon_days,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    return model


def save_month_model(
    model: DeltaDAMModel,
    month: dt.date,
    *,
    artifact_dir: Path = MODEL_ARTIFACT_DIR,
    set_latest: bool = True,
    prefix: str = "morning_pulse_monthly",
    latest_name: str = "latest.pkl",
) -> Path:
    """Save as <prefix>_<YYYY-MM>.pkl (atomic) and optionally repoint `latest_name` at it."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{month_label(month)}.pkl"
    path = artifact_dir / name
    tmp = path.with_suffix(".pkl.tmp")
    model.save(tmp)
    os.replace(tmp, path)
    if set_latest:
        link_tmp = artifact_dir / f"{latest_name}.tmp"
        link_tmp.unlink(missing_ok=True)
        link_tmp.symlink_to(name)
        os.replace(link_tmp, artifact_dir / latest_name)
    return path
