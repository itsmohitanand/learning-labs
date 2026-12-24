"""Does fresher, hub-level weather explain the part of ΔDAM(t+1) that MorningPulse misses, and does it trade?

Surprise = ΔDAM(t+1) − μ (monthly walk-forward MorningPulse OOF). Inputs: forecast change for t+1 vs t at solar,
wind and load hubs, built three ways from Open-Meteo previous-runs hourly data:
  d1   — day-1 lead for every hour of t+1 (optimistic: runs for t+1 afternoon are issued after 09:30 on t)
  asof — day-1 for t+1 hours 00–09 (runs issued before 09:30 on t), day-2 for the rest (what 09:30 can know)
  d2   — day-2 lead for every hour (conservative)
Ridge on 5 regional composites, monthly expanding walk-forward. Then μ' = μ + predicted surprise goes through the
MorningPulse rule (|μ'|·P ≥ 190) in a one-position MCX backtest (09:30 bid/ask entry, close t+1 exit, fees).

  uv run python -m analysis.scripts.wx_fresh_weather_test
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
from scipy.stats import norm

from prod.tech.config import MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_mcx_rank1_panel

HOURLY = "data/weather/open_meteo_archived_forecasts/prevruns_d1d2_hourly_11hubs.parquet"
VARS = {"sw": "shortwave_radiation", "rain": "precipitation", "t2m": "temperature_2m", "wind": "wind_speed_10m"}
TEST_START = dt.date(2025, 11, 1)


def daily_versions() -> pl.DataFrame:
    h = pl.read_parquet(HOURLY).with_columns(
        pl.col("time").str.slice(0, 10).str.to_date().alias("vd"), pl.col("time").str.slice(11, 2).cast(pl.Int32).alias("hr"))
    aggs = []
    for k, v in VARS.items():
        f = pl.sum if k == "rain" else pl.mean
        a1, a2 = f"{v}_previous_day1", f"{v}_previous_day2"
        aggs += [f(a1).alias(f"{k}_d1"), f(a2).alias(f"{k}_d2"),
                 f(pl.when(pl.col("hr") <= 9).then(pl.col(a1)).otherwise(pl.col(a2))).alias(f"{k}_asof")]
    d = h.group_by("hub", "vd").agg(aggs).sort("hub", "vd")
    nx = lambda c: pl.col(c).shift(-1).over("hub")  # noqa: E731  (row t -> value for t+1)
    cols = []
    for ver in ("d1", "asof", "d2"):
        cols += [(nx(f"{k}_{ver}") - pl.col(f"{k}_d1")).alias(f"{k}_chg_{ver}") for k in VARS]
        cols.append((nx(f"t2m_{ver}") - nx("t2m_d2")).alias(f"t2m_rev_{ver}"))
    d = d.with_columns(cols).rename({"vd": "date"})
    return d.pivot(on="hub", index="date", values=[c.meta.output_name() for c in cols])


def composites(ver: str) -> dict[str, list[str]]:
    return {
        "sun_RJ": [f"sw_chg_{ver}_{h}" for h in ("fatehgarh", "bhadla_solar", "khavda_hybrid")],
        "sun_S": [f"sw_chg_{ver}_{h}" for h in ("pavagada_solar", "hyderabad", "chennai")],
        "rain_solar": [f"rain_chg_{ver}_{h}" for h in ("fatehgarh", "bhadla_solar", "hyderabad")],
        "t2m_rev_N": [f"t2m_rev_{ver}_{h}" for h in ("delhi", "lucknow", "patna", "fatehgarh")],
        "wind_W": [f"wind_chg_{ver}_{h}" for h in ("khavda_hybrid", "pune", "mumbai")],
    }


def ridge(X: np.ndarray, y: np.ndarray, lam: float = 10.0):
    m, s = X.mean(0), X.std(0) + 1e-9
    Z = (X - m) / s
    b = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - m) / s) @ b + y.mean()


def walk_forward_surprise(x: pl.DataFrame, ver: str) -> pl.DataFrame:
    C = composites(ver)
    z = x.with_columns([pl.mean_horizontal([pl.col(c) for c in v]).alias(k) for k, v in C.items()]).drop_nulls(list(C)).drop_nans(list(C))
    ks, out = list(C), []
    for m in sorted(z["m"].unique()):
        # a row dated d needs DAM(d+1); keep a 2-day gap before the month so every training target is published
        tr = z.filter(pl.col("date") < dt.date.fromisoformat(m + "-01") - dt.timedelta(days=2))
        te = z.filter(pl.col("m") == m)
        if tr.height < 180:
            continue
        f = ridge(tr.select(ks).to_numpy(), tr["surprise"].to_numpy())
        out.append(te.with_columns(pl.Series("ps", f(te.select(ks).to_numpy()))))
    o = pl.concat(out)
    s, p, y = o["surprise"].to_numpy(), o["ps"].to_numpy(), o["y_true"].to_numpy()
    r2 = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()  # noqa: E731
    yrs = "  ".join(f"{yr} {np.corrcoef(g['surprise'], g['ps'])[0, 1]:+.2f}"
                    for (yr,), g in sorted(o.with_columns(pl.col("date").dt.year().alias("yr")).group_by("yr"), key=lambda q: q[0]))
    print(f"  {ver:<5} raw corr w/ surprise: " + "  ".join(f"{k} {np.corrcoef(z[k], z['surprise'])[0, 1]:+.2f}" for k in ks))
    print(f"        walk-forward n={o.height}: corr(pred, surprise) {np.corrcoef(s, p)[0, 1]:+.3f} | "
          f"ΔDAM R² {r2(y, o['mu'].to_numpy()):.4f} → {r2(y, o['mu'].to_numpy() + p):.4f} | by year {yrs}")
    return o.select("date", "ps")


def mcx_days() -> pl.DataFrame:
    P = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570)).filter(pl.col("in_deliv"))
    return P.filter(pl.all_horizontal([pl.col(c).is_finite() for c in ("b10", "a10")])).select("date", "b10", "a10", "p1_cb", "p1_ca").sort("date")


def simulate(days: pl.DataFrame, side: np.ndarray) -> pl.DataFrame:
    """One position at a time; a signal while a position is open (incl. its exit day) is skipped."""
    b, a, cb, ca = (days[c].to_numpy() for c in ("b10", "a10", "p1_cb", "p1_ca"))
    trades, busy = [], -1
    for i in range(days.height):
        s = int(side[i])
        if i <= busy or s == 0:
            continue
        ent, ex = (a[i], cb[i]) if s > 0 else (b[i], ca[i])
        if not np.isfinite(ex):
            continue
        trades.append((days["date"][i], s, s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
        busy = i + 1
    return pl.DataFrame(trades, schema=["date", "side", "pnl"], orient="row")


def report(name: str, T: pl.DataFrame) -> None:
    eq = T["pnl"].cum_sum()
    dd = float((eq - eq.cum_max()).min())
    mo = T.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    t = mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo)))
    q = T.group_by((pl.col("date").dt.year().cast(pl.String) + "Q" + ((pl.col("date").dt.month() - 1) // 3 + 1).cast(pl.String)).alias("q")).agg(pl.col("pnl").sum()).sort("q")
    print(f"  {name:<34} trades {T.height:>3}  net ₹{T['pnl'].sum():>9,.0f}  win {100 * (T['pnl'] > 0).mean():>3.0f}%  "
          f"maxDD ₹{dd:>8,.0f}  bad mo {int((mo < 0).sum())}/{len(mo)}  t {t:.2f}")
    print("        by Q: " + "  ".join(f"{k} {v / 1000:+.0f}k" for k, v in q.iter_rows()))


def main() -> None:
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win", "y_true")
    oof = oof.with_columns((pl.col("y_true") - pl.col("mu")).alias("surprise"))
    x = oof.drop_nulls("surprise").join(daily_versions(), on="date").sort("date").with_columns(pl.col("date").dt.strftime("%Y-%m").alias("m"))
    print(f"Weather vs MorningPulse DAM surprise ({x['date'].min()} → {x['date'].max()}):")
    preds = {ver: walk_forward_surprise(x, ver) for ver in ("d1", "asof", "d2")}

    days = mcx_days().join(oof.select("date", "mu", "sd", "p_win"), on="date").filter(pl.col("date") >= TEST_START)
    for ver in ("d1", "asof", "d2"):
        days = days.join(preds[ver].rename({"ps": f"ps_{ver}"}), on="date", how="left")
    days = days.drop_nulls(["ps_d1", "ps_asof", "ps_d2"])
    mu, sd, pw = (days[c].to_numpy() for c in ("mu", "sd", "p_win"))
    z_up = norm.ppf(np.clip(np.where(mu > 0, pw, 1 - pw), 1e-4, 1 - 1e-4))  # P(up) in z units

    def side_for(mu_: np.ndarray, z_: np.ndarray, thr: float = 190.0) -> np.ndarray:
        p_up = norm.cdf(z_)
        score = np.abs(mu_) * np.where(mu_ > 0, p_up, 1 - p_up)
        return np.where(score >= thr, np.sign(mu_), 0).astype(int)

    print(f"\nMCX one-position backtest, {days['date'].min()} → {days['date'].max()}, 09:30 entry, 1 lot:")
    report("MorningPulse as now", simulate(days, side_for(mu, z_up)))
    for ver in ("d1", "asof", "d2"):
        ps = days[f"ps_{ver}"].to_numpy()
        report(f"μ + weather surprise ({ver})", simulate(days, side_for(mu + ps, z_up + ps / sd)))
    ps = days["ps_asof"].to_numpy()
    report("MP, skip if asof weather opposes", simulate(days, side_for(mu, z_up) * (np.sign(ps) * np.sign(mu) >= 0)))


if __name__ == "__main__":
    main()
