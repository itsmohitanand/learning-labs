#!/usr/bin/env python3
"""Rigorous bid/ask backtest of ELECDMBL momentum, D-1 DAM drift, and combined signals.

Strictly zero look-ahead, Polars + NumPy only (no pandas).
Uses actual L1 Bid/Ask fills extracted directly from all 373 TickData/ zips.
Lot size = 50 MWh, explicit RT fee = Rs 1.804/MWh (Rs 90.18/lot @ Rs 5,000/MWh).
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
TICK_DIR = ROOT / "TickData"
IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
FEE_RT = 1.804  # Rs/MWh
LOT_MWH = 50.0

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def parse_expiry(tkr: str) -> dt.date:
    s = tkr.replace("ELECDMBL", "").split("FUT")[0]
    return dt.date(2000 + int(s[5:7]), MONTH_MAP[s[2:5].upper()], int(s[:2]))


def eval_trade(name: str, gross_mid: np.ndarray, gross_taker: np.ndarray, yr: np.ndarray) -> None:
    def stats(gm: np.ndarray, gt: np.ndarray) -> str:
        if len(gm) < 5:
            return f"n={len(gm)}"
        mk = gm - FEE_RT
        tk = gt - FEE_RT
        t_mk = mk.mean() / (mk.std() / np.sqrt(len(mk)) + 1e-9)
        t_tk = tk.mean() / (tk.std() / np.sqrt(len(tk)) + 1e-9)
        cum_tk = np.cumsum(tk)
        dd_tk = float(np.max(np.maximum.accumulate(cum_tk) - cum_tk)) if len(cum_tk) else 0.0
        pf_mk = mk[mk > 0].sum() / (abs(mk[mk < 0].sum()) + 1e-9)
        pf_tk = tk[tk > 0].sum() / (abs(tk[tk < 0].sum()) + 1e-9)
        return (
            f"n={len(gm):3d} | mid={gm.mean():+6.2f} (hit {np.mean(gm>0)*100:4.1f}%) | "
            f"mk_net={mk.mean():+6.2f} (t={t_mk:+4.2f}, PF={pf_mk:4.2f}) | "
            f"tk_net={tk.mean():+6.2f} (t={t_tk:+4.2f}, PF={pf_tk:4.2f}, DD={dd_tk:5.0f})"
        )

    print(f"  [{name}]")
    print(f"    ALL : {stats(gross_mid, gross_taker)}")
    for y in (2025, 2026):
        m = yr == y
        print(f"    {y}: {stats(gross_mid[m], gross_taker[m])}")


def load_intraday_panel() -> pl.DataFrame:
    rows: list[dict] = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            dated = sorted((parse_expiry(Path(n).name.replace(".csv", "")), n, Path(n).name.replace(".csv", "")) for n in names)
            for rank, (exp, fn, tkr) in enumerate(dated[:2], start=1):
                raw = zf.read(fn)
                if not raw:
                    continue
                df = (
                    pl.read_csv(
                        io.BytesIO(raw),
                        schema_overrides={
                            "Date": pl.String, "Time": pl.String,
                            "BuyPrice": pl.Float64, "SellPrice": pl.Float64,
                            "LTQ": pl.Float64,
                        },
                    )
                    .filter(
                        (pl.col("BuyPrice") > 0)
                        & (pl.col("SellPrice") > 0)
                        & (pl.col("SellPrice") >= pl.col("BuyPrice"))
                    )
                    .with_columns(
                        (
                            pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600
                            + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60
                        ).alias("sec"),
                        (0.5 * (pl.col("BuyPrice") + pl.col("SellPrice"))).alias("mid"),
                    )
                )
                if df.height < 15:
                    continue
                dd, mm, yyyy = df["Date"][0].split("/")
                tdate = dt.date(int(yyyy), int(mm), int(dd))

                def snap(t0: int, t1: int, first: bool) -> tuple[float, float]:
                    sub = df.filter((pl.col("sec") >= t0) & (pl.col("sec") <= t1))
                    if sub.is_empty():
                        return (float("nan"), float("nan"))
                    i = 0 if first else -1
                    return (float(sub["BuyPrice"][i]), float(sub["SellPrice"][i]))

                ob, oa = snap(9 * 3600 + 300, 10 * 3600 + 1800, True)   # 09:05-10:30 open (skip auction noise)
                b12, a12 = snap(11 * 3600, 12 * 3600 + 1800, False)
                b13, a13 = snap(12 * 3600 + 1800, 13 * 3600 + 1800, False)
                b14, a14 = snap(13 * 3600 + 3600, 14 * 3600 + 1800, True)
                b15, a15 = snap(14 * 3600 + 1800, 15 * 3600 + 1800, False)
                b16, a16 = snap(15 * 3600 + 1800, 16 * 3600 + 1800, False)
                b18, a18 = snap(17 * 3600 + 1800, 18 * 3600 + 1800, False)
                b20, a20 = snap(19 * 3600 + 1800, 20 * 3600 + 1800, False)
                cb, ca = snap(21 * 3600, 23 * 3600 + 3600, False)

                rows.append(
                    {
                        "date": tdate,
                        "yr": tdate.year,
                        "rank": rank,
                        "ticker": tkr,
                        "expiry": exp,
                        "in_deliv": (tdate.year, tdate.month) == (exp.year, exp.month),
                        "open_b": ob, "open_a": oa,
                        "b12": b12, "a12": a12,
                        "b13": b13, "a13": a13,
                        "b14": b14, "a14": a14,
                        "b15": b15, "a15": a15,
                        "b16": b16, "a16": a16,
                        "b18": b18, "a18": a18,
                        "b20": b20, "a20": a20,
                        "close_b": cb, "close_a": ca,
                    }
                )
    return pl.DataFrame(rows).sort(["ticker", "date"])


def main() -> int:
    panel = load_intraday_panel().with_columns(
        (0.5 * (pl.col("open_b") + pl.col("open_a"))).alias("open_mid"),
        (0.5 * (pl.col("close_b") + pl.col("close_a"))).alias("close_mid"),
    )

    # Join D-1 DAM signal (published ~13:00-14:00 IST on trade date t for delivery t+1)
    dam = (
        pl.read_parquet(IEX_DAILY)
        .sort("date")
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
            pl.col("date").dt.strftime("%Y-%m").alias("deliv_ym"),
        )
        .select(
            (pl.col("date") - pl.duration(days=1)).alias("date"),
            "dam_chg_1d",
            "deliv_ym",
        )
    )

    # Build strict lagged returns per contract (no cross-expiry roll jumps!)
    p = (
        panel.join(dam, on="date", how="left")
        .sort(["ticker", "date"])
        .with_columns(
            (pl.col("close_mid") - pl.col("close_mid").shift(1)).over("ticker").alias("ret_1d"),
            (pl.col("close_mid") - pl.col("close_mid").shift(2)).over("ticker").alias("ret_2d"),
            (pl.col("close_mid") - pl.col("close_mid").shift(3)).over("ticker").alias("ret_3d"),
            (pl.col("close_mid") - pl.col("close_mid").shift(5)).over("ticker").alias("ret_5d"),
            # Forward SAME-contract executable prices (strictly t+1, t+2, t+3, t+5!)
            pl.col("open_b").shift(-1).over("ticker").alias("nxt_open_b"),
            pl.col("open_a").shift(-1).over("ticker").alias("nxt_open_a"),
            pl.col("close_b").shift(-1).over("ticker").alias("nxt_close_b"),
            pl.col("close_a").shift(-1).over("ticker").alias("nxt_close_a"),
            pl.col("close_b").shift(-2).over("ticker").alias("f2_close_b"),
            pl.col("close_a").shift(-2).over("ticker").alias("f2_close_a"),
            pl.col("close_b").shift(-3).over("ticker").alias("f3_close_b"),
            pl.col("close_a").shift(-3).over("ticker").alias("f3_close_a"),
            pl.col("close_b").shift(-5).over("ticker").alias("f5_close_b"),
            pl.col("close_a").shift(-5).over("ticker").alias("f5_close_a"),
            # Open -> Close on same day t (check intraday momentum vs overnight gap!)
            (pl.col("close_mid") - pl.col("open_mid")).alias("intra_t"),
            (pl.col("open_mid").shift(-1) - pl.col("close_mid")).over("ticker").alias("overnight_nxt"),
        )
    )

    print("=== 1. DIAGNOSTIC: WHERE DOES LAG-1 FUTURES MOMENTUM ACTUALLY LIVE? (Rank 1, Mid) ===")
    r1 = p.filter((pl.col("rank") == 1) & pl.col("ret_1d").is_finite() & pl.col("overnight_nxt").is_finite() & pl.col("nxt_close_b").is_finite())
    for label, target in [
        ("Close(t) -> Open(t+1) [Overnight]", (r1["open_mid"] * 0) + r1["overnight_nxt"].to_numpy()),
        ("Open(t+1) -> Close(t+1) [Intraday]", 0.5*(r1["nxt_close_b"]+r1["nxt_close_a"]).to_numpy() - 0.5*(r1["nxt_open_b"]+r1["nxt_open_a"]).to_numpy()),
        ("Close(t) -> Close(t+1) [Full 1d]", 0.5*(r1["nxt_close_b"]+r1["nxt_close_a"]).to_numpy() - r1["close_mid"].to_numpy()),
    ]:
        x = r1["ret_1d"].to_numpy()
        y = np.asarray(target, dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        mom = np.sign(x[ok]) * y[ok]
        t_s = mom.mean() / (mom.std() / np.sqrt(len(mom)) + 1e-9)
        print(f"  {label:38s}: corr={r:+.3f}, mean_mom={mom.mean():+6.2f} Rs/MWh, hit={np.mean(mom>0)*100:4.1f}%, t={t_s:+4.2f} (n={int(ok.sum())})")

    print("\n=== 2. REAL BID/ASK MOMENTUM BACKTEST (Enter Open(t+1), Hold to Close(t+k), NO look-ahead!) ===")
    for rk in (1, 2):
        print(f"\n--- Contract Rank {rk} ---")
        for look, sig_col in [(1, "ret_1d"), (2, "ret_2d"), (3, "ret_3d"), (5, "ret_5d")]:
            for hold, xb_col, xa_col in [
                (1, "nxt_close_b", "nxt_close_a"),
                (2, "f2_close_b", "f2_close_a"),
                (3, "f3_close_b", "f3_close_a"),
                (5, "f5_close_b", "f5_close_a"),
            ]:
                if look != hold and not (look == 1 and hold in (1, 3)) and not (look == 3 and hold == 3):
                    continue
                sub = p.filter(
                    (pl.col("rank") == rk)
                    & pl.col(sig_col).is_finite()
                    & pl.col("nxt_open_b").is_finite()
                    & pl.col("nxt_open_a").is_finite()
                    & pl.col(xb_col).is_finite()
                    & pl.col(xa_col).is_finite()
                )
                sgn = np.sign(sub[sig_col].to_numpy())
                eb, ea = sub["nxt_open_b"].to_numpy(), sub["nxt_open_a"].to_numpy()
                xb, xa = sub[xb_col].to_numpy(), sub[xa_col].to_numpy()
                gm = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
                gt = np.where(sgn > 0, xb - ea, eb - xa)
                eval_trade(f"L={look}d, H={hold}d", gm, gt, sub["yr"].to_numpy())

    print("\n=== 3. D-1 DAM SIGNAL: EXACT INTRADAY TIMING CURVE (Rank 1, In Delivery Month, |Δ1d|>=300) ===")
    d1 = p.filter((pl.col("rank") == 1) & pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= 300))
    windows = [
        ("12:00 -> 13:00", "b12", "a12", "b13", "a13"),
        ("13:00 -> 14:00", "b13", "a13", "b14", "a14"),
        ("14:00 -> 15:00", "b14", "a14", "b15", "a15"),
        ("14:00 -> 16:00", "b14", "a14", "b16", "a16"),
        ("14:00 -> 18:00", "b14", "a14", "b18", "a18"),
        ("14:00 -> 20:00", "b14", "a14", "b20", "a20"),
        ("14:00 -> Close", "b14", "a14", "close_b", "close_a"),
        ("14:00 -> Next Close", "b14", "a14", "nxt_close_b", "nxt_close_a"),
    ]
    for lbl, eb_c, ea_c, xb_c, xa_c in windows:
        s = d1.filter(pl.col(eb_c).is_finite() & pl.col(ea_c).is_finite() & pl.col(xb_c).is_finite() & pl.col(xa_c).is_finite())
        sgn = np.sign(s["dam_chg_1d"].to_numpy())
        eb, ea, xb, xa = s[eb_c].to_numpy(), s[ea_c].to_numpy(), s[xb_c].to_numpy(), s[xa_c].to_numpy()
        gm = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
        gt = np.where(sgn > 0, xb - ea, eb - xa)
        mk = gm - FEE_RT
        tk = gt - FEE_RT
        print(
            f"  {lbl:20s}: n={s.height:3d} | mid={gm.mean():+6.2f} (hit {np.mean(gm>0)*100:4.1f}%) | "
            f"mk_net={mk.mean():+6.2f} (t={mk.mean()/(mk.std()/np.sqrt(len(mk))+1e-9):+4.2f}) | "
            f"tk_net={tk.mean():+6.2f} (t={tk.mean()/(tk.std()/np.sqrt(len(tk))+1e-9):+4.2f})"
        )

    print("\n=== 4. SIGNAL ORTHOGONALITY & COMBO: D-1 DAM (|Δ1d|>=300) + SAME-SIGN MOMENTUM (ret_1d) ===")
    c = p.filter(
        (pl.col("rank") == 1) & pl.col("in_deliv")
        & pl.col("dam_chg_1d").is_finite() & pl.col("ret_1d").is_finite()
        & pl.col("b14").is_finite() & pl.col("close_b").is_finite()
    )
    corr_sig = np.corrcoef(c["dam_chg_1d"].to_numpy(), c["ret_1d"].to_numpy())[0, 1]
    print(f"  corr(dam_chg_1d, ret_1d_prior) = {corr_sig:+.3f} (n={c.height})")

    # Compare: only D-1 |Δ1d|>=300 vs AGREE with ret_1d vs DISAGREE
    for lbl, filt in [
        ("DAM |Δ1d|>=300 ALL", pl.col("dam_chg_1d").abs() >= 300),
        ("DAM |Δ1d|>=300 AGREE ret_1d", (pl.col("dam_chg_1d").abs() >= 300) & (pl.col("dam_chg_1d") * pl.col("ret_1d") > 0)),
        ("DAM |Δ1d|>=300 OPPOSE ret_1d", (pl.col("dam_chg_1d").abs() >= 300) & (pl.col("dam_chg_1d") * pl.col("ret_1d") < 0)),
    ]:
        s = c.filter(filt)
        sgn = np.sign(s["dam_chg_1d"].to_numpy())
        eb, ea = s["b14"].to_numpy(), s["a14"].to_numpy()
        xb, xa = s["close_b"].to_numpy(), s["close_a"].to_numpy()
        gm = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
        gt = np.where(sgn > 0, xb - ea, eb - xa)
        eval_trade(lbl, gm, gt, s["yr"].to_numpy())

    # Total Rs/lot summary for 1 lot = 50 MWh
    print("\n  [Dollar/Rupee scale reminder: 1 lot = 50 MWh -> Rs +10/MWh = Rs +500/lot per trade]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
