"""Clean, reusable walk-forward fold generator & two-stage OOF runner.

Supports three calendar-aligned fold frequencies:
  - `weekly`    : ISO calendar weeks (Monday -> Sunday, e.g. '2026-W51')
  - `monthly`   : Calendar months (1st -> last day, e.g. '2026-12')
  - `quarterly` : Calendar quarters (Q1..Q4, e.g. '2026-Q4')

Zero lookahead: every fold `F_k` trains strictly on dates `< F_k.start`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

from prod.quant.models import DeltaDAMConfig, DeltaDAMModel, build_stage2_context, ew_weights
from prod.quant.predictors import IdentityTransform, JaxEWRidgeModel, JaxMLPRegressor, JaxResidualCFM, RankGaussTransform, RegularizedXGBModel

FoldFreq = Literal["weekly", "monthly", "quarterly"]


@dataclass(frozen=True)
class WalkForwardFold:
    label: str
    start: dt.date
    end: dt.date


def period_label(d: dt.date, freq: FoldFreq) -> str:
    """Return calendar-aligned period label (`2026-W51`, `2026-12`, or `2026-Q4`)."""
    if freq == "weekly":
        iso = d.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    if freq == "monthly":
        return f"{d.year}-{d.month:02d}"
    if freq == "quarterly":
        return f"{d.year}-Q{(d.month - 1) // 3 + 1}"
    raise ValueError(f"Unsupported fold freq: {freq!r}")


def period_bounds(label: str, freq: FoldFreq) -> tuple[dt.date, dt.date]:
    """Return inclusive `(start_date, end_date)` for a calendar period label."""
    if freq == "weekly":
        yr_s, wk_s = label.split("-W")
        start = dt.date.fromisocalendar(int(yr_s), int(wk_s), 1)  # Monday
        return start, start + dt.timedelta(days=6)                # Sunday
    if freq == "monthly":
        yr, mo = int(label[:4]), int(label[5:7])
        start = dt.date(yr, mo, 1)
        end = dt.date(yr, 12, 31) if mo == 12 else dt.date(yr, mo + 1, 1) - dt.timedelta(days=1)
        return start, end
    if freq == "quarterly":
        yr, q = int(label[:4]), int(label[-1])
        m0 = (q - 1) * 3 + 1
        start = dt.date(yr, m0, 1)
        end = dt.date(yr, 12, 31) if q == 4 else dt.date(yr, m0 + 3, 1) - dt.timedelta(days=1)
        return start, end
    raise ValueError(f"Unsupported fold freq: {freq!r}")


def iter_folds(
    dates: list[dt.date],
    freq: FoldFreq,
    *,
    start_date: dt.date,
    min_train_rows: int = 180,
    horizon_days: int = 1,
) -> list[tuple[WalkForwardFold, np.ndarray, np.ndarray]]:
    """Build ordered `(fold, train_mask, test_mask)` tuples with zero lookahead.

    `horizon_days`: the target of a row dated d is fully known once DAM(d + horizon_days) is published (on day
    d + horizon_days - 1, 15:00). A training row is used only if that happens before the fold starts:
    d + horizon_days - 1 < fold start. 1 (next-day ΔDAM) reproduces the plain `d < fold start` split.
    """
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    labels = np.array([period_label(d, freq) for d in dates])
    min_label = period_label(start_date, freq)

    folds = []
    for lbl in sorted(set(l for l in labels if l >= min_label)):
        start, end = period_bounds(lbl, freq)
        tr = d_ord + (horizon_days - 1) < start.toordinal()
        te = labels == lbl
        if tr.sum() >= min_train_rows and te.sum() > 0:
            folds.append((WalkForwardFold(lbl, start, end), tr, te))
    return folds


def run_stage1_oof(
    df: pl.DataFrame,
    feat_cols: list[str],
    cal_cols: list[str],
    cfg: DeltaDAMConfig,
    *,
    freq: FoldFreq = "monthly",
    oof_start: dt.date = dt.date(2023, 1, 1),
    horizon_days: int = 1,
) -> pl.DataFrame:
    """Expanding walk-forward Stage-1 OOF for Raw & Rank-Gauss branches."""
    X_all = df.select(feat_cols).to_numpy().astype(np.float64)
    X_cal = df.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df["date"].to_list()
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    vol14 = df["vol14_ddam"].to_numpy().astype(np.float64)
    cap_f = df["d15_cap_frac"].to_numpy().astype(np.float64)

    rows = []
    for fi, (fold, tr, te) in enumerate(iter_folds(dates, freq, start_date=oof_start, horizon_days=horizon_days)):
        w_ew = ew_weights(d_ord[tr], cfg.ew_half_life_days)
        ytr = y_all[tr]

        pc = JaxEWRidgeModel(l2_alpha=30.0).fit(X_cal[tr], ytr, w_ew).predict(X_cal[te])

        rx = RegularizedXGBModel().fit(X_all[tr], ytr, w_ew).predict(X_all[te])
        rn = JaxMLPRegressor(
            n_ens=cfg.mlp_n_ens, hid=cfg.mlp_hid, n_steps=cfg.mlp_steps,
            refit_full=False, seed=cfg.stage1_seed + fi,
        ).fit(X_all[tr], ytr, w_ew).predict(X_all[te])

        rg = RankGaussTransform().fit(ytr)
        gtr = rg.forward(ytr)
        gx = RegularizedXGBModel().fit(X_all[tr], gtr, w_ew).predict(X_all[te])
        gn = JaxMLPRegressor(
            n_ens=cfg.mlp_n_ens, hid=cfg.mlp_hid, n_steps=cfg.mlp_steps,
            refit_full=False, seed=cfg.stage1_seed + fi,
        ).fit(X_all[tr], gtr, w_ew).predict(X_all[te])

        for j, i in enumerate(np.nonzero(te)[0]):
            rows.append({
                "date": dates[i], "fold": fold.label, "y_true": float(y_all[i]), "y_cal": float(pc[j]),
                "raw_xgb": float(rx[j]), "raw_nn": float(rn[j]), "raw_xn": 0.5 * (float(rx[j]) + float(rn[j])),
                "raw_dis": abs(float(rx[j]) - float(rn[j])),
                "g_xgb": float(gx[j]), "g_nn": float(gn[j]), "g_blend": 0.5 * (float(gx[j]) + float(gn[j])),
                "g_dis": abs(float(gx[j]) - float(gn[j])),
                "vol14": float(vol14[i]), "d15_cap_frac": float(cap_f[i]),
            })
    return pl.DataFrame(rows).sort("date")


def run_stage2_oof(
    s1: pl.DataFrame,
    cfg: DeltaDAMConfig,
    *,
    freq: FoldFreq = "monthly",
    eval_start: dt.date = dt.date(2024, 1, 1),
    horizon_days: int = 1,
) -> dict:
    """Expanding walk-forward Stage-2B (Raw + Rank-Gauss PIT-CFM -> 50/50 Mixture)."""
    dates = s1["date"].to_list()
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    yt_all = s1["y_true"].to_numpy()
    yc_all = s1["y_cal"].to_numpy()
    vol_all = s1["vol14"].to_numpy()
    cap_all = s1["d15_cap_frac"].to_numpy()

    Z_raw = build_stage2_context(s1["raw_xgb"].to_numpy(), s1["raw_nn"].to_numpy(), vol_all, cap_all)
    Z_g = build_stage2_context(s1["g_xgb"].to_numpy(), s1["g_nn"].to_numpy(), vol_all, cap_all)
    yb_raw = s1["raw_xn"].to_numpy()
    yb_g = s1["g_blend"].to_numpy()

    S_raw_l, S_g_l, yt_l, yc_l, dt_l = [], [], [], [], []
    for fi, (_, tr, te) in enumerate(iter_folds(dates, freq, start_date=eval_start, horizon_days=horizon_days)):
        w_ew = ew_weights(d_ord[tr], cfg.ew_half_life_days)

        cfm_r = JaxResidualCFM(
            n_ens=cfg.cfm_n_ens, hid=cfg.cfm_hid, n_steps=cfg.cfm_steps,
            n_samples_per_seed=cfg.cfm_samples_per_seed, heavy_df=cfg.cfm_heavy_df,
            refit_full=False, seed=cfg.stage2_seed + fi,
        ).fit(Z_raw[tr], yt_all[tr] - yb_raw[tr], w_ew)
        ys_r = yb_raw[te][:, None] + cfm_r.sample(Z_raw[te])

        rg = RankGaussTransform().fit(yt_all[tr])
        cfm_g = JaxResidualCFM(
            n_ens=cfg.cfm_n_ens, hid=cfg.cfm_hid, n_steps=cfg.cfm_steps,
            n_samples_per_seed=cfg.cfm_samples_per_seed, heavy_df=cfg.cfm_heavy_df,
            refit_full=False, seed=cfg.stage2_seed + fi,
        ).fit(Z_g[tr], rg.forward(yt_all[tr]) - yb_g[tr], w_ew)
        ys_g = rg.inverse(yb_g[te][:, None] + cfm_g.sample(Z_g[te]))

        S_raw_l.append(ys_r)
        S_g_l.append(ys_g)
        yt_l.extend(yt_all[te].tolist())
        yc_l.extend(yc_all[te].tolist())
        dt_l.extend([dates[i] for i in np.nonzero(te)[0]])

    S_raw = np.concatenate(S_raw_l, axis=0)
    S_g = np.concatenate(S_g_l, axis=0)
    return {
        "dates": dt_l,
        "y_true": np.array(yt_l),
        "y_cal": np.array(yc_l),
        "S_raw": S_raw,
        "S_rg": S_g,
        "S_mix": np.concatenate([S_raw, S_g], axis=1),
    }


def fit_production_model(
    df: pl.DataFrame,
    s1: pl.DataFrame,
    feat_cols: list[str],
    cfg: DeltaDAMConfig,
    *,
    branch: str = "mixture",
) -> DeltaDAMModel:
    """Fit the final DeltaDAMModel on full history + Stage-1 OOF (refit_full=False).

    Default `branch='mixture'` trains `DeltaDAMCFM` (50/50 Raw + Rank-Gauss PIT-CFM).
    """
    X_full = df.select(feat_cols).to_numpy().astype(np.float64)
    y_full = df["target_delta_dam"].to_numpy().astype(np.float64)
    w_full = ew_weights(np.array([d.toordinal() for d in df["date"].to_list()], dtype=np.float64), cfg.ew_half_life_days)
    w_oof = ew_weights(np.array([d.toordinal() for d in s1["date"].to_list()], dtype=np.float64), cfg.ew_half_life_days)
    yt_oof = s1["y_true"].to_numpy()
    vol_oof = s1["vol14"].to_numpy()
    cap_oof = s1["d15_cap_frac"].to_numpy()

    model = DeltaDAMModel(cfg)
    raw_b = None
    rg_b = None
    if branch in ("raw", "mixture"):
        raw_b = model.fit_branch_from_oof(
            name="raw", transform=IdentityTransform(),
            X_all=X_full, y_all=y_full, w_all=w_full,
            y_xgb_oof=s1["raw_xgb"].to_numpy(), y_nn_oof=s1["raw_nn"].to_numpy(),
            w_oof=w_oof, y_oof_true=yt_oof, vol14_oof=vol_oof, cap_frac_oof=cap_oof,
            stage1_seed=cfg.stage1_seed + 99, stage2_seed=cfg.stage2_seed + 99,
        )
    if branch in ("rank_gauss", "mixture"):
        rg_b = model.fit_branch_from_oof(
            name="rank_gauss", transform=RankGaussTransform(),
            X_all=X_full, y_all=y_full, w_all=w_full,
            y_xgb_oof=s1["g_xgb"].to_numpy(), y_nn_oof=s1["g_nn"].to_numpy(),
            w_oof=w_oof, y_oof_true=yt_oof, vol14_oof=vol_oof, cap_frac_oof=cap_oof,
            stage1_seed=cfg.stage1_seed + 99, stage2_seed=cfg.stage2_seed + 99,
        )

    if branch == "mixture":
        model.name = "DeltaDAMCFM"
        model.branches_ = [raw_b, rg_b]
    elif branch == "raw":
        model.name = "DeltaDAM_RawCFM"
        model.branches_ = [raw_b]
    elif branch == "rank_gauss":
        model.name = "DeltaDAM_RankGaussCFM"
        model.branches_ = [rg_b]
    else:
        raise ValueError(f"Unsupported branch={branch!r}; choose 'mixture', 'raw', or 'rank_gauss'")
    return model
