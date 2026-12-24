"""Fair-value dataset for the front (delivery-month) ELECDMBL contract, decided at 14:00 IST on day t.

At 14:00 on t the DAM for t+1 has cleared, so the month M = month(t) splits into
  K = days of M up to t+1 (known)      R = days of M after t+1 (unknown)
  DDR(M) = (PV_K + PV_R) / (V_K + V_R)     with PV = sum(MCP * MCV), V = sum(MCV)

Target B (trained on DAM history since 2022-04):  y_B = log(VWAP_R / A_t),  A_t = DAM VWAP of days t-5..t+1.
Target C (evaluated on MCX, 2025-07+):           mispricing = DDR(M) - F_t,  F_t = futures mid at 14:00 on t.

Futures-implied VWAP_R (same units as the B forecast):
  (F_t * (V_K + V_R_hat) - PV_K) / V_R_hat,   V_R_hat = remaining days x trailing 7-day mean MCV (no lookahead).

  uv run python -m analysis.scripts.fair_value_dataset
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from prod.tech.config import DATA_DIR, IEX_DIR, TICK_DIR
from prod.tech.data_feeds import parse_expiry

OUT_PATH = DATA_DIR / "datasets" / "fair_value_front.parquet"
DECISION_MIN = 14 * 60  # 14:00 IST
FRESH_MIN = 60          # quote must be from the last hour before 14:00


def build_target_b(dam: pl.DataFrame) -> pl.DataFrame:
    """One row per decision day t (14:00): known/remaining split of month(t) and target B."""
    d = (
        dam.select("date", pl.col("mcp_rs_mwh").alias("p"), pl.col("mcv_mwh").alias("v"))
        .sort("date")
        .with_columns((pl.col("p") * pl.col("v")).alias("pv"), pl.col("date").dt.truncate("1mo").alias("m"))
        .with_columns(
            pl.col("pv").cum_sum().over("m").alias("cpv"), pl.col("v").cum_sum().over("m").alias("cv"),
            pl.col("pv").sum().over("m").alias("pv_m"), pl.col("v").sum().over("m").alias("v_m"),
            pl.len().over("m").alias("n_obs_m"),
            pl.col("date").dt.month_end().alias("m_end"),
        )
        .with_columns(
            # 7-day VWAP ending on this day (used as the anchor ending on t+1) and trailing mean volume
            (pl.col("pv").rolling_sum(7) / pl.col("v").rolling_sum(7)).alias("vwap7"),
            pl.col("v").rolling_mean(7).alias("v_ma7"),
        )
    )
    # the row for day t+1 carries everything known at 14:00 on t; re-key it to t
    k = d.select(
        (pl.col("date") - pl.duration(days=1)).alias("date"),
        pl.col("date").alias("known_through"), "m", "m_end", "n_obs_m",
        pl.col("cpv").alias("pv_k"), pl.col("cv").alias("v_k"),
        (pl.col("pv_m") - pl.col("cpv")).alias("pv_r"), (pl.col("v_m") - pl.col("cv")).alias("v_r"),
        pl.col("pv_m"), pl.col("v_m"),
        pl.col("vwap7").alias("anchor"), "v_ma7", pl.col("p").alias("dam_next"),
    )
    out = (
        k.filter(pl.col("date").dt.truncate("1mo") == pl.col("m"))  # t and t+1 in the same month
        .with_columns(
            (pl.col("m_end") - pl.col("known_through")).dt.total_days().alias("n_rem"),
            pl.col("m_end").dt.day().alias("n_days_m"),
        )
        .filter(pl.col("n_rem") >= 1)
        .with_columns(
            (pl.col("n_obs_m") == pl.col("n_days_m")).alias("month_complete"),
            (pl.col("pv_k") / pl.col("v_k")).alias("vwap_k"),
            (pl.col("pv_r") / pl.col("v_r")).alias("vwap_r"),
            (pl.col("pv_m") / pl.col("v_m")).alias("ddr"),
            (pl.col("n_rem") * pl.col("v_ma7")).alias("v_r_hat"),
        )
        .with_columns(
            (pl.col("vwap_r") / pl.col("anchor")).log().alias("y_b"),
            (pl.col("v_k") / (pl.col("v_k") + pl.col("v_r_hat"))).alias("w_k_hat"),
        )
        .drop("n_obs_m")
        .sort("date")
    )
    return out


def load_front_futures_at(tick_dir: Path = TICK_DIR, decision_min: int = DECISION_MIN) -> pl.DataFrame:
    """Delivery-month contract's last bid/ask in the hour before 14:00 on each MCX trading day."""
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
                    continue  # only the contract delivering in this month
                s = (
                    q.with_columns((pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int64)).alias("mn"))
                    .filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice"))
                            & (pl.col("mn") < decision_min) & (pl.col("mn") >= decision_min - FRESH_MIN))
                )
                if s.is_empty():
                    continue
                bid, ask = float(s["BuyPrice"][-1]), float(s["SellPrice"][-1])
                rows.append({"date": td, "ticker": tkr, "expiry": exp, "bid14": bid, "ask14": ask, "mid14": 0.5 * (bid + ask)})
    return pl.DataFrame(rows).unique(subset=["date"], keep="first").sort("date")


def main() -> int:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet")
    b = build_target_b(dam)
    fut = load_front_futures_at()
    df = b.join(fut, on="date", how="left").with_columns(
        ((pl.col("mid14") * (pl.col("v_k") + pl.col("v_r_hat")) - pl.col("pv_k")) / pl.col("v_r_hat")).alias("fut_implied_vwap_r"),
        (pl.col("ddr") - pl.col("mid14")).alias("mispricing_c"),
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT_PATH)

    full = df.filter(pl.col("month_complete"))
    print(f"Target B rows: {df.height} ({df['date'].min()} -> {df['date'].max()}), complete months: {full['m'].n_unique()}, "
          f"rows with 14:00 futures: {df['mid14'].is_not_null().sum()} ({fut['date'].min()} -> {fut['date'].max()})")
    print("y_B = log(VWAP_R / anchor): mean %.4f sd %.4f" % (full["y_b"].mean(), full["y_b"].std()))

    # Baselines on the settlement itself, comparable to the futures price (rows that have a 14:00 quote)
    def ddr_from(vwap_r_hat: pl.Expr) -> pl.Expr:
        return (pl.col("pv_k") + vwap_r_hat * pl.col("v_r_hat")) / (pl.col("v_k") + pl.col("v_r_hat"))

    ev = full.filter(pl.col("mid14").is_not_null()).with_columns(
        ddr_from(pl.col("anchor")).alias("ddr_anchor"),
        ddr_from(pl.col("vwap_k")).alias("ddr_known"),
        (pl.col("n_rem") // 7).clip(0, 3).alias("wk_bucket"),
    )
    print(f"\n=== Forecasting the settlement (DDR), {ev.height} decision days with a 14:00 futures quote ===")
    print("MAE ₹/MWh by weeks remaining (0 = <7 days left):")
    tab = ev.group_by("wk_bucket").agg(
        pl.len().alias("n"),
        (pl.col("ddr_anchor") - pl.col("ddr")).abs().mean().round(0).alias("mae_anchor7d"),
        (pl.col("ddr_known") - pl.col("ddr")).abs().mean().round(0).alias("mae_month_so_far"),
        (pl.col("mid14") - pl.col("ddr")).abs().mean().round(0).alias("mae_futures"),
        (pl.col("ddr") - pl.col("mid14")).mean().round(0).alias("mean_mispricing"),
    ).sort("wk_bucket")
    with pl.Config(tbl_width_chars=160):
        print(tab)
    for c in ("ddr_anchor", "ddr_known", "mid14"):
        print(f"  overall MAE {c:<11} {float((ev[c] - ev['ddr']).abs().mean()):7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
