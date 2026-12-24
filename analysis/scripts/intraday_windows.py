"""Front-month ELECDMBL futures moves in fixed intraday windows, and what predicts them.

Snapshots (last quote in the hour before each time, front contract by expiry):
  10:00, 12:00, 18:00, 23:25 (close).   Windows: ON = close(t-1) -> 10:00,  W1 = 10-12,  W2 = 12-18,  W3 = 18-close.
Information timing: RTM 00-09 IST and the MorningPulse forecast are known at 10:00; DAM(t+1) is published at 15:00,
so the DAM surprise is known at the start of W3 (18:00), not W2.

  uv run python -m analysis.scripts.intraday_windows
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from analysis.scripts.fair_value_snapshots import cluster_t
from prod.tech.config import DATA_DIR, IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.data_feeds import load_iex_bundle, parse_expiry

SNAPS = {"s10": 10 * 60, "s12": 12 * 60, "s18": 18 * 60, "s23": 23 * 60 + 25}
FRESH_MIN = 60
FEE_RS, LOT_MWH = 90.0, 50.0
OUT_PATH = DATA_DIR / "datasets" / "intraday_windows.parquet"


def load() -> pl.DataFrame:
    rows = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not names:
                continue
            exp, name = min((parse_expiry(Path(n).name), n) for n in names)  # front contract = nearest expiry
            raw = zf.read(name)
            if not raw:
                continue
            q = pl.read_csv(io.BytesIO(raw), schema_overrides={"Date": pl.String, "Time": pl.String, "BuyPrice": pl.Float64, "SellPrice": pl.Float64})
            if q.height < 20:
                continue
            dd, mm, yy = q["Date"][0].split("/")
            td = dt.date(int(yy), int(mm), int(dd))
            q = q.with_columns((pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int64)).alias("mn")).filter(
                (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
            row = {"date": td, "ticker": Path(name).name.replace(".csv", ""), "expiry": exp}
            for k, s in SNAPS.items():
                w = q.filter((pl.col("mn") < s) & (pl.col("mn") >= s - FRESH_MIN))
                b, a = (float(w["BuyPrice"][-1]), float(w["SellPrice"][-1])) if not w.is_empty() else (None, None)
                row[f"{k}_bid"], row[f"{k}_ask"] = b, a
                row[f"{k}_mid"] = 0.5 * (b + a) if b is not None else None
            rows.append(row)
    return pl.DataFrame(rows).unique(subset=["date"], keep="first").sort("date")


def build() -> pl.DataFrame:
    df = load()
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("dam")).sort("date")
    iex = load_iex_bundle(IEX_DIR)
    rtm15, dam15 = iex["rtm_15min"], iex["dam_15min"]
    rtm_morn = (
        rtm15.filter(pl.col("block_idx") <= 35).group_by("date").agg(pl.col("mcp_rs_mwh").mean().alias("rtm09"))
        .join(dam15.filter(pl.col("block_idx") <= 35).group_by("date").agg(pl.col("mcp_rs_mwh").mean().alias("dam09")), on="date")
        .select("date", (pl.col("rtm09") - pl.col("dam09")).alias("rtm_spd_09"))
    )
    mp = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", pl.col("mu").alias("mp_mu"))
    df = (
        df.join(dam, on="date", how="left")
        .join(dam.select((pl.col("date") - pl.duration(days=1)).alias("date"), pl.col("dam").alias("dam_next")), on="date", how="left")
        .join(rtm_morn, on="date", how="left").join(mp, on="date", how="left")
        .sort("date")
        .with_columns(
            pl.col("s23_mid").shift(1).over("ticker").alias("prev_close_mid"),
            pl.col("s23_mid").shift(2).over("ticker").alias("prev2_close_mid"),
        )
        .with_columns(
            (pl.col("s10_mid") - pl.col("prev_close_mid")).alias("d_on"),
            (pl.col("s12_mid") - pl.col("s10_mid")).alias("d_w1"),
            (pl.col("s18_mid") - pl.col("s12_mid")).alias("d_w2"),
            (pl.col("s23_mid") - pl.col("s18_mid")).alias("d_w3"),
            (pl.col("prev_close_mid") - pl.col("prev2_close_mid")).alias("d_prevday"),
            (pl.col("dam_next") - pl.col("dam")).alias("dam_surprise"),  # known at 18:00 (published 15:00)
            pl.col("date").dt.truncate("1mo").cast(pl.String).alias("m"),
            pl.col("date").dt.month().is_in([11, 12, 1, 2]).alias("winter"),
        )
        .filter(pl.col("date") < pl.col("expiry"))  # expiry day closes at 12:00
    )
    df.write_parquet(OUT_PATH)
    return df


WINDOWS = {"W1 10-12": ("s10", "s12", "d_w1"), "W2 12-18": ("s12", "s18", "d_w2"), "W3 18-close": ("s18", "s23", "d_w3"),
           "10-18": ("s10", "s18", None), "10-close": ("s10", "s23", None), "12-close": ("s12", "s23", None)}

SIGNALS = {  # name -> (column, windows it is known for)
    "prev day move": ("d_prevday", ["W1 10-12", "W2 12-18", "W3 18-close", "10-18", "10-close", "12-close"]),
    "overnight move": ("d_on", ["W1 10-12", "W2 12-18", "W3 18-close", "10-18", "10-close", "12-close"]),
    "MorningPulse mu": ("mp_mu", ["W1 10-12", "W2 12-18", "W3 18-close", "10-18", "10-close", "12-close"]),
    "RTM-DAM 00-09": ("rtm_spd_09", ["W1 10-12", "W2 12-18", "W3 18-close", "10-18", "10-close", "12-close"]),
    "W1 move": ("d_w1", ["W2 12-18", "W3 18-close", "12-close"]),
    "W2 move": ("d_w2", ["W3 18-close"]),
    "DAM(t+1)-DAM(t)": ("dam_surprise", ["W3 18-close"]),
}


def main() -> int:
    df = build()
    print(f"days: {df.height} ({df['date'].min()} -> {df['date'].max()}), months: {df['m'].n_unique()}")

    print("\n=== Move size vs cost (₹/MWh; cost = half-spread at entry + exit + ₹1.8 fees) ===")
    for w, (a, b, _) in WINDOWS.items():
        x = df.filter(pl.col(f"{a}_mid").is_not_null() & pl.col(f"{b}_mid").is_not_null())
        mv = (x[f"{b}_mid"] - x[f"{a}_mid"]).abs()
        cost = 0.5 * (x[f"{a}_ask"] - x[f"{a}_bid"]) + 0.5 * (x[f"{b}_ask"] - x[f"{b}_bid"]) + FEE_RS / LOT_MWH
        print(f"  {w:<12} n={x.height:>3} median|move|={mv.median():6.1f} mean|move|={mv.mean():6.1f} median cost={cost.median():5.1f} ratio={mv.median() / cost.median():4.1f}x")

    print("\n=== Signal -> window: Spearman corr, and 1-lot PnL trading sign(signal) at bid/ask (month-clustered t) ===")
    out = []
    for sname, (col, wins) in SIGNALS.items():
        for w in wins:
            a, b, _ = WINDOWS[w]
            x = df.filter(pl.col(col).is_not_null() & (pl.col(col) != 0) & pl.col(f"{a}_bid").is_not_null() & pl.col(f"{b}_bid").is_not_null())
            if x.height < 30:
                continue
            for direction in (1, -1):
                side = direction * np.sign(x[col].to_numpy())
                entry = np.where(side > 0, x[f"{a}_ask"], x[f"{a}_bid"])
                exitp = np.where(side > 0, x[f"{b}_bid"], x[f"{b}_ask"])
                pnl = side * (exitp - entry) * LOT_MWH - FEE_RS
                t, p, _ = cluster_t(pnl, x["m"].to_numpy())
                rho = float(pl.DataFrame({"s": x[col], "m": x[f"{b}_mid"] - x[f"{a}_mid"]}).select(pl.corr("s", "m", method="spearman")).item())
                out.append({"signal": sname, "rule": "follow" if direction > 0 else "fade", "window": w, "n": x.height, "rho": round(rho, 3),
                            "win": round(float(np.mean(pnl > 0)), 2), "total_rs": round(float(pnl.sum())), "t": round(t, 2), "p": round(p, 3)})
    res = pl.DataFrame(out).sort("t", descending=True)
    with pl.Config(tbl_rows=60, tbl_width_chars=200):
        print(res.filter(pl.col("rule") == "follow").sort("signal", "window"))
        print("\nTop 10 by t (either direction):")
        print(res.head(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
