"""Is demand / generation-mix / weather-level information worth a model? Cheap test on MorningPulse's own errors.

Target: residual e(t) = ΔDAM(t) - mu(t), ΔDAM(t) = MCP(t+1) - MCP(t), mu = walk-forward OOF forecast of the current
DeltaDAMCFM (data/mcx/ablation_re/oof_baseline_53.parquet, 2024-01 -> 2026-12). If a candidate cannot explain any of
e, adding it to MP will not help, whatever the model.

Candidates for trade date t, as known at 09:30 IST on t (non-stationarity removed: ratios to trailing windows,
anomalies to the same calendar window of earlier years, changes):
  weather (Open-Meteo previous-runs, load-weighted national, forecast for t+1 issued on t):
    t2m_anom_clim   T(t+1) - mean T over +-15 calendar days in earlier years
    t2m_anom_14d    T(t+1) - mean T(t-13..t)            (heat/cold spell vs the recent norm)
    cdd_anom_14d, hdd_anom_14d                          (same for degree days)
  demand / mix (Grid-India PSP daily, report for day d assumed usable from 09:30 on d+2 unless its publish date
  says d+1; NPP 3-min data for days it covers):
    dem_vs_7d       log E(d) - log mean E(d-7..d-1)     (E = all-India energy met, d = newest day known)
    dem_vs_wk       log E(d) - log E(d-7)               (same weekday last week)
    dem_yoy         log mean7 E - log mean7 E one year earlier
    re_share_dev    (solar+wind)/E on d minus its 7-day mean
    peak_vs_7d      log peak MW(d) vs 7-day mean
    shortage_mu     energy shortage on d (MU)
Prints per-feature Spearman / Newey-West t on e, walk-forward ridge OOS R2 of e, and MP-trade hit-rate effect.

  uv run python -m analysis.scripts.fundamentals_worth_it
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl

from prod.tech.config import MCX_CACHE_DIR, PSP_DIR, WEATHER_DIR

OOF = MCX_CACHE_DIR / "ablation_re" / "oof_baseline_53.parquet"


def nw_t(y: np.ndarray, x: np.ndarray, lags: int = 5) -> tuple[float, float]:
    """OLS slope of y on standardized x with Newey-West t."""
    x = (x - x.mean()) / (x.std() + 1e-12)
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    n = len(y)
    S = (X * u[:, None]).T @ (X * u[:, None]) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = (X[k:] * u[k:, None]).T @ (X[:-k] * u[:-k, None]) / n
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X / n)
    V = XtX_inv @ S @ XtX_inv / n
    return float(beta[1]), float(beta[1] / np.sqrt(V[1, 1]))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def weather_feats() -> pl.DataFrame:
    raw = pl.read_parquet(WEATHER_DIR / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet")
    pw = json.loads((PSP_DIR / "psp_empirical_weights.json").read_text())
    reg_w = pw.get("demand_weights") or pw.get("load_share") or {}
    cnt = raw.select("hub", "region").unique().group_by("region").len()
    w = (raw.select("hub", "region").unique().join(cnt, on="region")
         .with_columns((pl.col("region").replace_strict(reg_w, default=0.1).cast(pl.Float64) / pl.col("len")).alias("w")))
    w = w.with_columns(pl.col("w") / pl.col("w").sum()).select("hub", "w")
    nat = (raw.join(w, on="hub").group_by("date").agg(
        (pl.col("t2m_fcst_d1") * pl.col("w")).sum().alias("T"),
        ((pl.col("t2m_fcst_d1") - 24).clip(lower_bound=0) * pl.col("w")).sum().alias("cdd"),
        ((18 - pl.col("t2m_fcst_d1")).clip(lower_bound=0) * pl.col("w")).sum().alias("hdd"),
    ).sort("date"))
    # row d holds the forecast FOR d issued on d-1. For trade date t we want the forecast for t+1 (issued on t).
    doy = nat.with_columns(pl.col("date").dt.ordinal_day().alias("doy"), pl.col("date").dt.year().alias("yr"))
    clim = []
    for r in doy.iter_rows(named=True):  # small (1.7k rows): climatology from EARLIER years only
        past = doy.filter((pl.col("yr") < r["yr"]) & (((pl.col("doy") - r["doy"]).abs() <= 15) | ((pl.col("doy") - r["doy"]).abs() >= 350)))
        clim.append(past["T"].mean() if past.height >= 20 else None)
    doy = doy.with_columns(pl.Series("T_clim", clim, dtype=pl.Float64))
    out = doy.with_columns(
        (pl.col("T") - pl.col("T_clim")).alias("t2m_anom_clim_for"),
        (pl.col("T") - pl.col("T").shift(1).rolling_mean(14)).alias("t2m_anom_14d_for"),
        (pl.col("cdd") - pl.col("cdd").shift(1).rolling_mean(14)).alias("cdd_anom_14d_for"),
        (pl.col("hdd") - pl.col("hdd").shift(1).rolling_mean(14)).alias("hdd_anom_14d_for"),
    )
    # shift: value for day t+1 placed on trade date t
    cols = ["t2m_anom_clim", "t2m_anom_14d", "cdd_anom_14d", "hdd_anom_14d"]
    return out.sort("date").select("date", *[pl.col(f"{c}_for").shift(-1).alias(c) for c in cols])


def psp_feats() -> pl.DataFrame | None:
    p = PSP_DIR / "psp_regional_daily.parquet"
    if not p.exists():
        return None
    reg = pl.read_parquet(p)
    tot = reg.filter(pl.col("region") == "TOTAL") if "region" in reg.columns else reg
    need = {"date", "energy_met_mu", "solar_mu", "wind_mu", "peak_demand_mw", "energy_shortage_mu"}
    if not need.issubset(tot.columns):
        print("PSP table columns:", tot.columns)
        return None
    d = tot.select(*need).unique("date").sort("date").with_columns(pl.col(c).cast(pl.Float64) for c in need - {"date"})
    full = pl.DataFrame({"date": pl.date_range(d["date"].min(), d["date"].max(), "1d", eager=True)}).join(d, on="date", how="left")
    E = pl.col("energy_met_mu")
    full = full.with_columns(
        (E.log() - E.shift(1).rolling_mean(7, min_samples=5).log()).alias("dem_vs_7d"),
        (E.log() - E.shift(7).log()).alias("dem_vs_wk"),
        (E.rolling_mean(7, min_samples=5).log() - E.rolling_mean(7, min_samples=5).shift(364).log()).alias("dem_yoy"),
        ((pl.col("solar_mu") + pl.col("wind_mu")) / E).alias("re_share"),
        (pl.col("peak_demand_mw").log() - pl.col("peak_demand_mw").shift(1).rolling_mean(7, min_samples=5).log()).alias("peak_vs_7d"),
        pl.col("energy_shortage_mu").alias("shortage_mu"),
    ).with_columns((pl.col("re_share") - pl.col("re_share").shift(1).rolling_mean(7, min_samples=5)).alias("re_share_dev"))
    cols = ["dem_vs_7d", "dem_vs_wk", "dem_yoy", "re_share_dev", "peak_vs_7d", "shortage_mu"]
    # known at 09:30 on t: report for d = t-2 (conservative: PSP for d-1 usually appears late morning on t)
    return full.select((pl.col("date") + pl.duration(days=2)).alias("date"), *cols)


def dfc_feats() -> pl.DataFrame | None:
    """Grid-India week-ahead demand forecast for t+1, as known at 09:30 on t (only PDFs published before day t).

    dfc_vs_today  log F(t+1) - log F(t)                 forecast step from today to tomorrow
    dfc_vs_7d     log F(t+1) - log mean E(t-8..t-2)     tomorrow's forecast vs the last known week of actuals
    dfc_vs_wk     log F(t+1) - log E(t-6)               vs the same weekday last week (actual)
    dfc_bias7     mean log F(d) - log E(d), d = t-8..t-2 Grid-India's recent forecast error
    dfc_adj_7d    dfc_vs_7d - dfc_bias7                  bias-corrected
    eve_vs_today  same as dfc_vs_today for 18:00-22:00 blocks
    eve_vs_7d     evening F(t+1) vs evening forecast mean over t-8..t-2 (forecast-to-forecast, same source)
    """
    from prod.tech.config import DATA_DIR
    fp = DATA_DIR / "fundamentals" / "grid_india_dfc" / "demand_forecast.parquet"
    pp = PSP_DIR / "psp_regional_daily.parquet"
    if not fp.exists() or not pp.exists():
        return None
    f = pl.read_parquet(fp).with_columns(pl.col("ts").dt.date().alias("day"))
    daily = f.group_by("published", "day").agg(
        pl.col("demand_mw").mean().alias("F"),
        pl.col("demand_mw").filter(pl.col("block").is_between(72, 87)).mean().alias("Fe"))
    E = (pl.read_parquet(pp).filter(pl.col("region") == "TOTAL").select("date", (pl.col("energy_met_mu") * 1000 / 24).alias("E"))
         .unique("date").sort("date"))
    dates = pl.DataFrame({"date": pl.date_range(dt.date(2023, 10, 1), dt.date(2027, 1, 3), "1d", eager=True)})

    def vintage(offset: int, name: str, fe: str) -> pl.DataFrame:
        # newest forecast of day t+offset published strictly before t
        j = dates.with_columns((pl.col("date") + pl.duration(days=offset)).alias("day")).join(daily, on="day", how="inner")
        j = j.filter(pl.col("published") < pl.col("date")).sort("published").group_by("date").agg(pl.col("F").last().alias(name), pl.col("Fe").last().alias(fe))
        return j
    t1 = vintage(1, "F1", "Fe1"); t0 = vintage(0, "F0", "Fe0")
    # best-known forecast of each past day (for the bias term): newest vintage of that day, which was published before it
    best = daily.filter(pl.col("published") < pl.col("day")).sort("published").group_by("day").agg(pl.col("F").last(), pl.col("Fe").last()).rename({"day": "date"})
    hist = dates.join(E, on="date", how="left").join(best, on="date", how="left").sort("date").with_columns(
        (pl.col("F").log() - pl.col("E").log()).alias("err"))
    hist = hist.with_columns(
        pl.col("E").shift(2).rolling_mean(7, min_samples=5).alias("E7"),
        pl.col("E").shift(6).alias("Ewk"),
        pl.col("err").shift(2).rolling_mean(7, min_samples=4).alias("dfc_bias7"),
        pl.col("Fe").shift(2).rolling_mean(7, min_samples=4).alias("Fe7"))
    out = hist.select("date", "E7", "Ewk", "dfc_bias7", "Fe7").join(t1, on="date", how="left").join(t0, on="date", how="left")
    return out.select(
        "date",
        (pl.col("F1").log() - pl.col("F0").log()).alias("dfc_vs_today"),
        (pl.col("F1").log() - pl.col("E7").log()).alias("dfc_vs_7d"),
        (pl.col("F1").log() - pl.col("Ewk").log()).alias("dfc_vs_wk"),
        "dfc_bias7",
        (pl.col("F1").log() - pl.col("E7").log() - pl.col("dfc_bias7")).alias("dfc_adj_7d"),
        (pl.col("Fe1").log() - pl.col("Fe0").log()).alias("eve_vs_today"),
        (pl.col("Fe1").log() - pl.col("Fe7").log()).alias("eve_vs_7d"),
    )


def walk_forward_ridge(df: pl.DataFrame, feats: list[str], lam: float = 10.0) -> tuple[float, np.ndarray]:
    months = df["date"].dt.strftime("%Y-%m").to_numpy()
    X_all = df.select(feats).to_numpy(); e = df["e"].to_numpy()
    pred = np.full(len(e), np.nan)
    for m in sorted(set(months)):
        tr = months < m; te = months == m
        if tr.sum() < 120:
            continue
        mu, sd = X_all[tr].mean(0), X_all[tr].std(0) + 1e-9
        Xtr = (X_all[tr] - mu) / sd; Xte = (X_all[te] - mu) / sd
        b = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(len(feats)), Xtr.T @ (e[tr] - e[tr].mean()))
        pred[te] = e[tr].mean() + Xte @ b
    ok = ~np.isnan(pred)
    r2 = 1 - np.sum((e[ok] - pred[ok]) ** 2) / np.sum((e[ok] - e[ok].mean()) ** 2)
    return float(r2), pred


def main() -> None:
    oof = pl.read_parquet(OOF).select("date", "y_true", "mu", "p_win").with_columns((pl.col("y_true") - pl.col("mu")).alias("e"))
    df = oof.join(weather_feats(), on="date", how="left")
    groups = {"weather": ["t2m_anom_clim", "t2m_anom_14d", "cdd_anom_14d", "hdd_anom_14d"]}
    psp = psp_feats()
    if psp is not None:
        df = df.join(psp, on="date", how="left")
        groups["demand_mix"] = ["dem_vs_7d", "dem_vs_wk", "dem_yoy", "re_share_dev", "peak_vs_7d", "shortage_mu"]
    else:
        print("(no PSP table yet: demand/mix candidates skipped)")
    dfc = dfc_feats()
    if dfc is not None:
        df = df.join(dfc, on="date", how="left")
        groups["demand_fcst"] = ["dfc_vs_today", "dfc_vs_7d", "dfc_vs_wk", "dfc_bias7", "dfc_adj_7d", "eve_vs_today", "eve_vs_7d"]
    print(f"OOF rows {df.height} ({df['date'].min()} -> {df['date'].max()}); residual sd ₹{df['e'].std():.0f}; "
          f"corr(mu, y)={np.corrcoef(df['mu'], df['y_true'])[0, 1]:.3f}\n")
    print(f"{'feature':<16}{'n':>6}{'rho(e)':>9}{'NW t':>8}{'rho(y)':>9}   rho(e) by year")
    for g, cols in groups.items():
        for c in cols:
            sub = df.drop_nulls([c]).filter(pl.col(c).is_finite())
            if sub.height < 100:
                print(f"{c:<16}{sub.height:>6}  (too few)"); continue
            x = sub[c].to_numpy(); e = sub["e"].to_numpy()
            _, t = nw_t(e, x)
            yrs = " ".join(f"{y}:{spearman(s[c].to_numpy(), s['e'].to_numpy()):+.3f}" for (y,), s in sub.group_by(pl.col("date").dt.year()) if s.height > 60)
            print(f"{c:<16}{sub.height:>6}{spearman(x, e):>+9.3f}{t:>+8.2f}{spearman(x, sub['y_true'].to_numpy()):>+9.3f}   {yrs}")
    print()
    for g, cols in groups.items():
        sub = df.drop_nulls(cols).filter(pl.all_horizontal([pl.col(c).is_finite() for c in cols])).sort("date")
        r2, pred = walk_forward_ridge(sub, cols)
        ok = ~np.isnan(pred)
        s = sub.filter(pl.Series(ok))
        mu2 = s["mu"].to_numpy() + pred[ok]
        y = s["y_true"].to_numpy(); mu = s["mu"].to_numpy()
        trade = (np.abs(mu) * s["p_win"].to_numpy()) >= 190
        hit0 = np.mean(np.sign(mu[trade]) == np.sign(y[trade])) * 100 if trade.any() else float("nan")
        hit1 = np.mean(np.sign(mu2[trade]) == np.sign(y[trade])) * 100 if trade.any() else float("nan")
        rmse0 = np.sqrt(np.mean((y - mu) ** 2)); rmse1 = np.sqrt(np.mean((y - mu2) ** 2))
        print(f"[{g}] walk-forward ridge on residual: n={ok.sum()} OOS R2(e)={r2:+.4f} | RMSE ₹{rmse0:.1f} -> ₹{rmse1:.1f} | "
              f"MP-trade days {trade.sum()}: sign hit {hit0:.1f}% -> {hit1:.1f}%")
    print("\nRule of thumb: |rho(e)| < 0.05 with |NW t| < 2 and OOS R2(e) <= 0 = not worth a model.")


if __name__ == "__main__":
    t0 = dt.datetime.now()
    main()
    print(f"[{(dt.datetime.now() - t0).seconds}s]")
