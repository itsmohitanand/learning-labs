"""Target C at 4 intraday snapshots: is the futures-implied price of the rest of the month tradeable?

Snapshots on each MCX day t at 10:00, 14:00, 18:00, 22:00 IST. IEX publishes DAM(t+1) at 15:00, so
  10:00 / 14:00 know DAM through t;   18:00 / 22:00 know DAM through t+1.
For the delivery-month contract (month M = month(t)):
  implied VWAP_R = (F * (V_K + V_R_hat) - PV_K) / V_R_hat      F = mid of the last quote in the hour before the snapshot
  e = true VWAP_R - implied VWAP_R    (market error on the remaining days; PnL/MWh to expiry = DDR - F ~ (1 - w_K) * e)
  anchor-fair DDR = (PV_K + A * V_R_hat) / (V_K + V_R_hat),  A = 7-day DAM VWAP ending on the last known day
V_R_hat = remaining days x trailing 7-day mean MCV (no lookahead).

  uv run python -m analysis.scripts.fair_value_snapshots
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from prod.tech.config import DATA_DIR, IEX_DIR, TICK_DIR
from prod.tech.data_feeds import parse_expiry

SNAP_MIN = [10 * 60, 14 * 60, 18 * 60, 22 * 60]
DAM_PUBLISH_MIN = 15 * 60
FRESH_MIN = 60
FEE_RS, LOT_MWH = 90.0, 50.0
OUT_PATH = DATA_DIR / "datasets" / "fair_value_snapshots.parquet"


def load_snapshots(tick_dir: Path = TICK_DIR) -> pl.DataFrame:
    rows = []
    for zp in sorted(tick_dir.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith(".csv"):
                    continue
                tkr = Path(name).name.replace(".csv", "")
                exp = parse_expiry(tkr)
                raw = zf.read(name)
                if not raw:
                    continue
                q = pl.read_csv(io.BytesIO(raw), schema_overrides={"Date": pl.String, "Time": pl.String, "BuyPrice": pl.Float64, "SellPrice": pl.Float64})
                if q.is_empty():
                    continue
                dd, mm, yy = q["Date"][0].split("/")
                td = dt.date(int(yy), int(mm), int(dd))
                if (exp.year, exp.month) != (td.year, td.month):
                    continue  # delivery-month contract only
                q = q.with_columns((pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int64)).alias("mn")).filter(
                    (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
                for s in SNAP_MIN:
                    w = q.filter((pl.col("mn") < s) & (pl.col("mn") >= s - FRESH_MIN))
                    if not w.is_empty():
                        b, a = float(w["BuyPrice"][-1]), float(w["SellPrice"][-1])
                        rows.append({"date": td, "snap_min": s, "ticker": tkr, "expiry": exp, "bid": b, "ask": a, "mid": 0.5 * (b + a)})
    return pl.DataFrame(rows).unique(subset=["date", "snap_min"], keep="first").sort("date", "snap_min")


def month_state(dam: pl.DataFrame) -> pl.DataFrame:
    """Per DAM day k: month-to-date PV/V through k, month totals, 7-day anchor and mean volume ending on k."""
    return (
        dam.select("date", pl.col("mcp_rs_mwh").alias("p"), pl.col("mcv_mwh").alias("v")).sort("date")
        .with_columns((pl.col("p") * pl.col("v")).alias("pv"), pl.col("date").dt.truncate("1mo").alias("m"))
        .with_columns(
            pl.col("pv").cum_sum().over("m").alias("pv_k"), pl.col("v").cum_sum().over("m").alias("v_k"),
            pl.col("pv").sum().over("m").alias("pv_m"), pl.col("v").sum().over("m").alias("v_m"),
            pl.len().over("m").alias("n_obs_m"), pl.col("date").dt.month_end().alias("m_end"),
            (pl.col("pv").rolling_sum(7) / pl.col("v").rolling_sum(7)).alias("anchor"),
            pl.col("v").rolling_mean(7).alias("v_ma7"),
        )
        .select(pl.col("date").alias("known_through"), pl.col("m").alias("m_k"), "pv_k", "v_k", "pv_m", "v_m", "n_obs_m", "m_end", "anchor", "v_ma7")
    )


def build() -> pl.DataFrame:
    snaps = load_snapshots()
    st = month_state(pl.read_parquet(IEX_DIR / "dam_daily.parquet"))
    df = (
        snaps.with_columns(
            pl.col("date").dt.truncate("1mo").alias("m"),
            pl.when(pl.col("snap_min") >= DAM_PUBLISH_MIN).then(pl.col("date") + pl.duration(days=1)).otherwise(pl.col("date")).alias("known_through"),
        )
        .join(st, on="known_through", how="inner")
        .filter(pl.col("m_k") == pl.col("m"))  # known day still inside the delivery month
        .with_columns((pl.col("m_end") - pl.col("known_through")).dt.total_days().alias("n_rem"))
        .filter(pl.col("n_rem") >= 1)
        .with_columns(
            (pl.col("n_obs_m") == pl.col("m_end").dt.day()).alias("month_complete"),
            (pl.col("n_rem") * pl.col("v_ma7")).alias("v_r_hat"),
            ((pl.col("pv_m") - pl.col("pv_k")) / (pl.col("v_m") - pl.col("v_k"))).alias("vwap_r"),
            (pl.col("pv_m") / pl.col("v_m")).alias("ddr"),
        )
        .with_columns(
            ((pl.col("mid") * (pl.col("v_k") + pl.col("v_r_hat")) - pl.col("pv_k")) / pl.col("v_r_hat")).alias("implied_vwap_r"),
            ((pl.col("pv_k") + pl.col("anchor") * pl.col("v_r_hat")) / (pl.col("v_k") + pl.col("v_r_hat"))).alias("fair_anchor"),
            (pl.col("v_k") / (pl.col("v_k") + pl.col("v_r_hat"))).alias("w_k"),
        )
        .with_columns(
            (pl.col("vwap_r") - pl.col("implied_vwap_r")).alias("e"),
            (pl.col("implied_vwap_r") / pl.col("anchor")).log().alias("gap_log"),
            (pl.col("fair_anchor") - pl.col("mid")).alias("sig"),
            (pl.col("ddr") - pl.col("mid")).alias("pnl_to_expiry"),  # OUTCOME (uses final DDR): never an input
            (pl.col("n_rem") // 7).clip(0, 3).alias("wk"),
        )
        .sort("date", "snap_min")
        # next snapshot of the same contract (exit for the short-horizon test)
        .with_columns(
            pl.col("mid").shift(-1).over("ticker").alias("mid_next"),
            pl.col("bid").shift(-1).over("ticker").alias("bid_next"),
            pl.col("ask").shift(-1).over("ticker").alias("ask_next"),
        )
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT_PATH)
    return df


def cluster_t(x: np.ndarray, groups: np.ndarray) -> tuple[float, float, int]:
    """t-stat of the mean with observations summed per cluster (month): honest when rows share an outcome."""
    g = pl.DataFrame({"g": groups, "x": x}).group_by("g").agg(pl.col("x").sum(), pl.len().alias("n"))
    s, n = g["x"].to_numpy(), g["n"].to_numpy()
    mean = s.sum() / n.sum()
    resid = s - mean * n
    se = np.sqrt((resid ** 2).sum()) / n.sum() * np.sqrt(len(s) / max(1, len(s) - 1))
    t = mean / se if se > 0 else float("nan")
    return t, 2 * (1 - stats.t.cdf(abs(t), df=max(1, len(s) - 1))), len(s)


def main() -> int:
    df = build()
    full = df.filter(pl.col("month_complete"))
    print(f"snapshots: {df.height} ({df['date'].min()} -> {df['date'].max()}), in complete months: {full.height}, months: {full['m'].n_unique()}")
    print(full.group_by("snap_min").agg(pl.len().alias("n")).sort("snap_min").to_dicts())

    print("\n=== 1. Is the market's implied remaining-days price biased?  e = true - implied (₹/MWh) ===")
    for key in ("snap_min", "wk"):
        rows = []
        for k, g in full.group_by(key):
            t, p, nm = cluster_t(g["e"].to_numpy(), g["m"].cast(pl.String).to_numpy())
            rows.append({key: k[0], "n": g.height, "mean_e": round(float(g["e"].mean()), 1), "median_e": round(float(g["e"].median()), 1),
                         "mae_e": round(float(g["e"].abs().mean()), 1), "month_t": round(t, 2), "p": round(p, 3), "months": nm})
        print(pl.DataFrame(rows).sort(key))

    print("\n=== 2. Does the gap to recent DAM predict the market's error?  corr(log(implied/anchor), e) ===")
    for k, g in sorted(full.group_by("wk"), key=lambda x: x[0]):
        r = float(np.corrcoef(g["gap_log"].to_numpy(), g["e"].to_numpy())[0, 1])
        print(f"  weeks left {k[0]}: n={g.height} corr={r:+.3f}")
    r_all = float(np.corrcoef(full["gap_log"].to_numpy(), full["e"].to_numpy())[0, 1])
    print(f"  all: corr={r_all:+.3f}  (negative = market over-extrapolates away from recent DAM)")

    print("\n=== 3. Trade sig = anchor_fair - F (1 lot, enter at bid/ask, fees ₹90) ===")
    for horizon, px_col in (("hold to expiry", "ddr"), ("exit next snapshot", None)):
        sub = full if px_col else full.filter(pl.col("bid_next").is_not_null())
        for thr in (0.0, 50.0, 100.0, 200.0):
            tr = sub.filter(pl.col("sig").abs() > thr)
            if tr.height < 10:
                continue
            side = np.sign(tr["sig"].to_numpy())
            entry = np.where(side > 0, tr["ask"].to_numpy(), tr["bid"].to_numpy())
            if px_col:
                exitp = tr["ddr"].to_numpy()
            else:
                exitp = np.where(side > 0, tr["bid_next"].to_numpy(), tr["ask_next"].to_numpy())
            pnl = side * (exitp - entry) * LOT_MWH - FEE_RS
            t, p, nm = cluster_t(pnl, tr["m"].cast(pl.String).to_numpy())
            print(f"  {horizon:<18} |sig|>{thr:>5.0f}: n={tr.height:>4} win={np.mean(pnl > 0):.0%} avg=₹{pnl.mean():>7,.0f} total=₹{pnl.sum():>10,.0f} month-clustered t={t:+.2f} p={p:.3f} ({nm} months)")

    print("\n=== 4. Does the futures price drift toward anchor-fair by the next snapshot?  corr(sig, ΔF) ===")
    nx = full.filter(pl.col("mid_next").is_not_null()).with_columns((pl.col("mid_next") - pl.col("mid")).alias("dF"))
    for k, g in sorted(nx.group_by("snap_min"), key=lambda x: x[0]):
        print(f"  from {k[0] // 60:02d}:00: n={g.height} corr={float(np.corrcoef(g['sig'].to_numpy(), g['dF'].to_numpy())[0, 1]):+.3f} "
              f"mean |ΔF|={float(g['dF'].abs().mean()):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
