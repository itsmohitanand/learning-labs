"""Week-ahead (WeekPulse) target and window features, known at 10:00 IST on day t.

Target (settlement formula over the next k days):
    target_week = VWAP(t+1 .. t+k) - DAM_t,   VWAP = sum(MCP*MCV) / sum(MCV),   k = 7 by default.
Window features for the k days t+1..t+k:
    calendar of the window's last day (day of week, weekend, holiday) and weekend / holiday share of the window;
    PSP-load-weighted national weather forecasts ISSUED ON DAY t for each day t+j (archived Open-Meteo previous-runs,
    lead j for j in 1,3,5,7; leads 2,4,6 = mean of neighbours), as change vs the forecast for day t
    (last day and window mean, for T2m and CDD24);
    anchor7_gap = VWAP(t-6..t) - DAM_t and lastweek_gap = VWAP(t+1-7 .. t+k-7) - DAM_t (fully known at t).
Matches analysis/scripts/week_ahead_dam.build (validated in the research walk-forward).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from prod.quant.features import INDIA_HOLIDAYS
from prod.tech.config import PSP_DIR, WEATHER_DIR

WEEK_K = 7
WEEK_WINDOW_COLS = [
    "last_dow", "last_is_weekend", "last_is_holiday", "win_weekend_share", "win_holiday_share",
    "wx_dt2m_last", "wx_dt2m_win", "wx_dcdd_last", "wx_dcdd_win", "anchor7_gap", "lastweek_gap",
]
WEATHER_WINDOW_COLS = ["wx_dt2m_last", "wx_dt2m_win", "wx_dcdd_last", "wx_dcdd_win"]
_LEADS = (1, 3, 5, 7)
_DEFAULT_REGION_W = {"WRLDC": 0.335, "SRLDC": 0.271, "NRLDC": 0.269, "ERLDC": 0.113, "NERLDC": 0.012}


def national_forecasts(weather_dir: Path = WEATHER_DIR, psp_dir: Path = PSP_DIR) -> pl.DataFrame:
    """PSP-load-weighted national T2m / CDD24 forecast per target date for leads 1/3/5/7 (issued date - lead)."""
    raw = pl.read_parquet(weather_dir / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet")
    reg_w = dict(_DEFAULT_REGION_W)
    pw = psp_dir / "psp_empirical_weights.json"
    if pw.exists():
        j = json.loads(pw.read_text())
        reg_w = j.get("demand_weights") or j.get("load_share") or reg_w
    hubs = raw.select("hub", "region").unique()
    w = (hubs.join(hubs.group_by("region").len(), on="region")
         .with_columns((pl.col("region").replace_strict(reg_w, default=0.1) / pl.col("len")).alias("w")))
    w = w.with_columns(pl.col("w") / pl.col("w").sum()).select("hub", "w")
    return (raw.join(w, on="hub").group_by("date").agg(
        *[(pl.col(f"t2m_fcst_d{k}") * pl.col("w")).sum().alias(f"t2m_l{k}") for k in _LEADS],
        *[((pl.col(f"t2m_fcst_d{k}") - 24.0).clip(lower_bound=0.0) * pl.col("w")).sum().alias(f"cdd_l{k}") for k in _LEADS],
    ).sort("date"))


def build_week_table(iex: dict[str, pl.DataFrame], *, k: int = WEEK_K, weather: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per DAM day t (from the 8th day on): `date`, `target_week` (null when t+k is not published yet),
    and WEEK_WINDOW_COLS. Weather columns stay null where a forecast is missing (callers decide how to handle)."""
    dam = iex["dam_daily"].select("date", pl.col("mcp_rs_mwh").alias("p"), pl.col("mcv_mwh").alias("v")).sort("date")
    d = dam["date"].to_numpy().astype("datetime64[D]")
    if len(d) > 1 and not (np.diff(d).astype(int) == 1).all():
        raise ValueError("DAM daily dates must be contiguous")
    n = len(d)
    p, v = dam["p"].to_numpy(), dam["v"].to_numpy()
    cpv, cv = np.r_[0.0, np.cumsum(p * v)], np.r_[0.0, np.cumsum(v)]

    def vwap(a: np.ndarray, b: np.ndarray) -> np.ndarray:  # inclusive index ranges a..b, NaN where out of range
        ok = (a >= 0) & (b < n)
        a_, b_ = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
        return np.where(ok, (cpv[b_ + 1] - cpv[a_]) / np.maximum(cv[b_ + 1] - cv[a_], 1e-9), np.nan)

    i = np.arange(n)
    target = vwap(i + 1, i + k) - p
    anchor7 = vwap(i - 6, i) - p
    lastweek = vwap(i + 1 - 7, i + k - 7) - p

    # window calendar (calendar days t+1..t+k; t+k may be beyond the last published DAM day)
    days = d[:, None] + np.arange(1, k + 1)[None, :]
    iso = ((days.astype("datetime64[D]").view("int64") - 4) % 7) + 1  # 1970-01-01 was a Thursday (iso 4)
    hol_set = np.array(sorted(INDIA_HOLIDAYS), dtype="datetime64[D]")
    is_wk = (iso >= 6).astype(float)
    is_hol = np.isin(days, hol_set).astype(float)

    # weather: forecast issued on t for day t+j (archive row t+j, lead j), minus lead-1 forecast for day t
    nf = national_forecasts() if weather is None else weather
    nf_d = nf["date"].to_numpy().astype("datetime64[D]")
    pos = {x: j for j, x in enumerate(nf_d.tolist())}

    def take(dates: np.ndarray, col: str) -> np.ndarray:
        arr = nf[col].to_numpy().astype(float)
        idx = np.array([pos.get(x, -1) for x in dates.tolist()])
        return np.where(idx >= 0, arr[np.clip(idx, 0, None)], np.nan)

    base_t, base_c = take(d, "t2m_l1"), take(d, "cdd_l1")
    dt2m = np.full((n, k), np.nan)
    dcdd = np.full((n, k), np.nan)
    for j in range(1, k + 1):
        if j in _LEADS:
            dj = d + np.timedelta64(j, "D")
            dt2m[:, j - 1] = take(dj, f"t2m_l{j}") - base_t
            dcdd[:, j - 1] = take(dj, f"cdd_l{j}") - base_c
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for j in range(2, k + 1, 2):
                if j not in _LEADS and j < k:
                    dt2m[:, j - 1] = np.nanmean(dt2m[:, [j - 2, j]], axis=1)
                    dcdd[:, j - 1] = np.nanmean(dcdd[:, [j - 2, j]], axis=1)
            win_t, win_c = np.nanmean(dt2m, axis=1), np.nanmean(dcdd, axis=1)

    out = pl.DataFrame({
        "date": dam["date"],
        "target_week": target,
        "last_dow": iso[:, -1].astype(np.int64),
        "last_is_weekend": is_wk[:, -1],
        "last_is_holiday": is_hol[:, -1],
        "win_weekend_share": is_wk.mean(1),
        "win_holiday_share": is_hol.mean(1),
        "wx_dt2m_last": dt2m[:, -1],
        "wx_dt2m_win": win_t,
        "wx_dcdd_last": dcdd[:, -1],
        "wx_dcdd_win": win_c,
        "anchor7_gap": anchor7,
        "lastweek_gap": lastweek,
    }).with_columns(pl.col(pl.Float64).fill_nan(None))
    return out.slice(7)


def join_week_features(feats: pl.DataFrame, week: pl.DataFrame) -> pl.DataFrame:
    """Attach the week table to the MorningPulse feature table; `target_delta_dam` := target_week (for walkforward)."""
    return (feats.drop("target_delta_dam", strict=False).join(week, on="date", how="inner")
            .with_columns(pl.col("target_week").alias("target_delta_dam"),
                          *[pl.col(c).cast(pl.Float64).fill_null(0.0) for c in WEEK_WINDOW_COLS])
            .sort("date"))


def week_feature_cols(feat_cols: list[str]) -> list[str]:
    return list(feat_cols) + WEEK_WINDOW_COLS


def last_window_day(t: dt.date, k: int = WEEK_K) -> dt.date:
    return t + dt.timedelta(days=k)
