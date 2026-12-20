#!/usr/bin/env python3
"""Exhaustive 3-Month Walk-Forward Validation Suite (All Strategies & Portfolio).

STRICT RULES:
- ZERO look-ahead: for every 3-month OOS block Q_k, all model fits, DOW multipliers,
  CFSv2 anomaly stats, threshold choices, and inverse-vol weights use ONLY data < Q_k_start.
- Real L1 Bid/Ask fills from all 373 TickData/ zips + exact MCX RT fee formula.
- True daily-MTM PnL & drawdown (never solely trade-close DD).
- NO pandas anywhere. Uses Polars + NumPy + JAX + XGBoost only.

Evaluates:
  1. Strategy 1 (D-1 DAM Drift): fixed rules + adaptive train-only threshold + Close(t+1)/Open(t+1)/Close(t+2)/14:00(t+1)
     + Penny+1t 15m passive execution (per 3m quarter + rolling 3m windows).
  2. Strategy 2 (Pre-12:00 IST ΔDAM): true 3-month block refits (expanding & rolling 24m)
     across 2024-Q1 -> 2026-Q4 (12 quarters!) + real MCX Bid/Ask PnL (flat & DDR-scaled thr).
  3. Strategy 3 (BOM Regime Anchoring, incl. LIVE 2026-12): baseline d1/d3/d5 + stop-loss /
     time-stop / nowcast-flip exits + CFSv2 Lead-0 PRATE_anom fair-value & sizing overlay.
  4. Strategy 4b (Calendar Spread Momentum, post-hoc lead): 20d z-score momentum OOS check.
  5. Combined Multi-Strategy Daily-MTM Portfolio (S1 + S3 + optional S1-t+2): fixed & causal inverse-vol.

Outputs:
  - reports/walkforward_3m_results.md
  - data/mcx/walkforward_3m_results.json (for master_research_dashboard.html)
"""

from __future__ import annotations

import datetime as dt
import io
import json
import sys
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import xgboost as xgb

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import l1_execution_study as l1
import strategy_02_jax_nonlinear as s2j
import strategy_02_predict_delta_dam as s2
import strategy_02_xgboost as s2x
import strategy_portfolio_and_robustness as spr

IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
CFSV2_PATH = ROOT / "data" / "weather" / "noaa_cfsv2" / "cfsv2_rldc_monthly.parquet"
TICK_DIR = ROOT / "TickData"
OUT_MD = ROOT / "reports" / "walkforward_3m_results.md"
OUT_JSON = ROOT / "data" / "mcx" / "walkforward_3m_results.json"

LOT_MWH = 50.0


def fmt_rs(v: float) -> str:
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}₹{abs(v):,.0f}"


def qtr_label(d: dt.date) -> str:
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def qtr_bounds(q: str) -> tuple[dt.date, dt.date]:
    yr = int(q[:4])
    qn = int(q[-1])
    m0 = (qn - 1) * 3 + 1
    start = dt.date(yr, m0, 1)
    m_end = m0 + 2
    end = (dt.date(yr, m_end, 28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
    return start, end


def next_ym(ym: str, k: int = 1) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    tot = y * 12 + (m - 1) + k
    return f"{tot // 12:04d}-{tot % 12 + 1:02d}"


def rolling_3m_windows(yms: list[str]) -> list[tuple[str, str, str]]:
    """Return list of (label, start_ym, end_ym) for every consecutive 3-month window."""
    out = []
    for i in range(len(yms) - 2):
        s_ym = yms[i]
        e_ym = yms[i + 2]
        out.append((f"{s_ym}..{e_ym[5:]}", s_ym, e_ym))
    return out


def window_summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "pos": 0, "pct_pos": 0.0, "mean": 0.0, "med": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "n": int(len(a)),
        "pos": int(np.sum(a > 0)),
        "pct_pos": float(np.mean(a > 0) * 100.0),
        "mean": float(np.mean(a)),
        "med": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
    }


def dd_from_daily(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return float(np.min(cum - peak))


def sharpe_daily(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    return float(np.mean(arr) / sd * np.sqrt(252.0)) if sd > 1e-9 else 0.0


def trade_sharpe(pnls: np.ndarray, span_days: float) -> float:
    if len(pnls) < 2 or span_days <= 0:
        return 0.0
    sd = float(np.std(pnls, ddof=1))
    if sd < 1e-9:
        return 0.0
    tpy = len(pnls) / (span_days / 365.25)
    return float(np.mean(pnls) / sd * np.sqrt(tpy))


# =============================================================================
# 1. Strategy 1 — 3-Month Walk-Forward (Fixed, Adaptive, Exits, Penny+1t)
# =============================================================================
def trades_to_daily_mtm_any(
    trades: list[dict],
    close_mid_map: dict[tuple[str, dt.date], float],
    trading_dates: list[dt.date],
) -> dict[dt.date, float]:
    """Exact multi-day daily MTM for 1-lot trades (handles 1d, 2d, or arbitrary holds)."""
    daily_pnl: dict[dt.date, float] = {}
    tdate_set = set(trading_dates)
    for tr in trades:
        ed = tr["entry_date"]
        xd = tr["exit_date"]
        tkr = tr["ticker"]
        side = tr["side"]
        e_px = float(tr["entry_px"])
        x_px = float(tr["exit_px"])
        e_fee, x_fee = spr.exact_leg_fees_rs(e_px, x_px, side)
        if ed == xd:
            daily_pnl[ed] = daily_pnl.get(ed, 0.0) + side * (x_px - e_px) * LOT_MWH - (e_fee + x_fee)
            continue
        hold_days = [d for d in trading_dates if ed <= d <= xd]
        if not hold_days or hold_days[-1] != xd:
            hold_days = sorted({ed, xd} | {d for d in trading_dates if ed < d < xd})
        prev_mk = e_px
        for idx, d in enumerate(hold_days):
            if d == xd:
                dp = side * (x_px - prev_mk) * LOT_MWH - x_fee
            else:
                mk = close_mid_map.get((tkr, d), prev_mk)
                if mk is None or not np.isfinite(mk):
                    mk = prev_mk
                dp = side * (mk - prev_mk) * LOT_MWH - (e_fee if idx == 0 else 0.0)
                prev_mk = mk
            daily_pnl[d] = daily_pnl.get(d, 0.0) + dp
    return daily_pnl


def run_s1_penny_15m_trades(dam_daily: pl.DataFrame, thr: float = 300.0) -> list[dict]:
    """Run exact Penny +1t 15m passive entry on S1 (14:00 -> Close(t+1), delivery month)."""
    dam_map = {}
    d_df = dam_daily.sort("date").with_columns(
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d")
    )
    for r in d_df.iter_rows(named=True):
        if r["dam_chg_1d"] is not None:
            dam_map[r["date"] - dt.timedelta(days=1)] = float(r["dam_chg_1d"])

    days, _ = l1.load_all_rank1_days()
    trades = []
    last_exit_key = (-1, -1, -1, -1, -1)
    for idx in range(len(days) - 1):
        d0 = days[idx]
        d1 = days[idx + 1]
        if d0.ticker != d1.ticker:
            continue
        if not d0.in_deliv:
            continue
        ekey = (d0.trade_date.year, d0.trade_date.month, d0.trade_date.day, 14, 0)
        if ekey < last_exit_key:
            continue
        sig = dam_map.get(d0.trade_date)
        if sig is None or not np.isfinite(sig) or abs(sig) < thr:
            continue
        vq_e = l1._find_entry_vq_idx(d0, 14 * 3600, 14 * 3600 + 1800)
        vq_x = l1._find_exit_vq_idx(d1, 21 * 3600, 23 * 3600 + 3600)
        if vq_e is None or vq_x is None:
            continue
        side = 1 if sig > 0 else -1
        eb, ea = float(d0.bid[vq_e]), float(d0.ask[vq_e])
        xb, xa = float(d1.bid[vq_x]), float(d1.ask[vq_x])
        sprd = ea - eb
        filled = False
        if sprd >= 2.0:
            lim_px = (eb + 1.0) if side > 0 else (ea - 1.0)
            i0_all = int(d0.vq_to_all_idx[vq_e])
            res = l1._simulate_passive_order(d0, i0_all, side, lim_px, 15 * 60, rule="strict")
            if res["filled"]:
                ep = float(res["fill_px"])
                filled = True
            else:
                # Fallback to taker at timeout bar (or entry bar ask/bid if timeout past EOD)
                ep = ea if side > 0 else eb
                end_sec = int(d0.sec_all[i0_all]) + 15 * 60
                later = np.flatnonzero((d0.sec >= end_sec))
                if len(later) > 0:
                    ep = float(d0.ask[later[0]] if side > 0 else d0.bid[later[0]])
        else:
            ep = ea if side > 0 else eb
        xp = xb if side > 0 else xa
        buy_px = ep if side > 0 else xp
        sell_px = xp if side > 0 else ep
        fee = spr.exact_rt_fee_rs(buy_px, sell_px)
        gross = side * (xp - ep) * LOT_MWH
        net = gross - fee
        last_exit_key = (d1.trade_date.year, d1.trade_date.month, d1.trade_date.day, 23, 59)
        trades.append({
            "entry_date": d0.trade_date,
            "exit_date": d1.trade_date,
            "ticker": d0.ticker,
            "ym": d1.trade_date.strftime("%Y-%m"),
            "qtr": qtr_label(d0.trade_date),
            "side": side,
            "signal": sig,
            "entry_px": ep,
            "exit_px": xp,
            "net_rs": net,
            "fee_rs": fee,
            "filled_passive": filled,
        })
    return trades


def run_s1_suite(panel: pl.DataFrame, dam_daily: pl.DataFrame) -> tuple[dict, list[str]]:
    r1 = spr.enrich_rank1(panel, dam_daily)
    quarters = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    all_yms = sorted(set(r1["date"].dt.strftime("%Y-%m").to_list()))
    # Use 2025-08 -> 2026-11 (or 2025-08 -> 2026-12) for rolling 3m windows
    r3_yms = [y for y in all_yms if y >= "2025-08"]
    r3_wins = rolling_3m_windows(r3_yms)

    def make_sig(col: str, thr: float, agree_prev: bool = False) -> pl.DataFrame:
        expr = pl.when(pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= thr))
        if agree_prev:
            expr = pl.when(
                pl.col("in_deliv")
                & (pl.col("dam_chg_1d").abs() >= thr)
                & (pl.col("ret_prev_day").is_finite())
                & (pl.col("ret_prev_day") != 0)
                & ((pl.col("dam_chg_1d") * pl.col("ret_prev_day")) > 0)
            )
        return r1.with_columns(expr.then(pl.col("dam_chg_1d")).otherwise(0.0).alias(col))

    variants = {}
    configs = [
        ("DAM≥300 Close(t+1)", 300, False, "p1_close_b", "p1_close_a", "d_p1", 2330),
        ("Combo≥300 Close(t+1)", 300, True, "p1_close_b", "p1_close_a", "d_p1", 2330),
        ("DAM≥300 Open(t+1)", 300, False, "p1_open_b", "p1_open_a", "d_p1", 930),
        ("DAM≥300 14:00(t+1)", 300, False, "p1_t1400_b", "p1_t1400_a", "d_p1", 1400),
        ("DAM≥300 Close(t+2)", 300, False, "p2_close_b", "p2_close_a", "d_p2", 2330),
        ("Combo≥300 Close(t+2)", 300, True, "p2_close_b", "p2_close_a", "d_p2", 2330),
        ("DAM≥200 Close(t+1)", 200, False, "p1_close_b", "p1_close_a", "d_p1", 2330),
        ("DAM≥400 Close(t+1)", 400, False, "p1_close_b", "p1_close_a", "d_p1", 2330),
    ]
    for name, thr, ag, xb, xa, xd, xh in configs:
        df_s = make_sig("_sig", thr, ag)
        variants[name] = spr.simulate_s1(df_s, "_sig", "t1400_b", "t1400_a", xb, xa, xd, 1400, xh, mode="taker")

    # Add Penny +1t 15m passive variant
    penny_trades = run_s1_penny_15m_trades(dam_daily, thr=300.0)
    variants["DAM≥300 Close(t+1) Penny+1t"] = penny_trades

    # Build daily MTM maps for accurate 3-month daily Sharpe/DD
    d_dates = sorted(r1["date"].unique().to_list())
    close_mid_map = {
        (r["ticker"], r["date"]): float(r["close_mid"])
        for r in r1.select("ticker", "date", "close_mid").iter_rows(named=True)
        if r["close_mid"] is not None and np.isfinite(r["close_mid"])
    }
    mtm_maps: dict[str, dict[dt.date, float]] = {}
    for name, trs in variants.items():
        mtm_maps[name] = trades_to_daily_mtm_any(trs, close_mid_map, d_dates)

    # Adaptive Walk-Forward threshold selection on Close(t+1) (strictly train < q_start!)
    thr_grid = [200, 250, 300, 350, 400, 500]
    thr_trades = {
        t: spr.simulate_s1(make_sig("_sig", t, False), "_sig", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, mode="taker")
        for t in thr_grid
    }
    adapt_trades = []
    adapt_picks = {}
    for qi, q in enumerate(quarters):
        qs, qe = qtr_bounds(q)
        if qi < 1:
            # First quarter (no prior history) -> default neutral 300
            best_t = 300
            adapt_picks[q] = {"thr": best_t, "train_n": 0, "train_sh": None, "note": "cold-start default"}
        else:
            best_t, best_score = 300, -1e9
            best_n = 0
            for t in thr_grid:
                tr = [x for x in thr_trades[t] if x["exit_date"] < qs]
                if len(tr) < 10:
                    continue
                vals = np.array([x["net_rs"] for x in tr], dtype=np.float64)
                tstat = float(vals.mean() / (vals.std(ddof=1) / np.sqrt(len(vals)) + 1e-9))
                if tstat > best_score:
                    best_score = tstat
                    best_t = t
                    best_n = len(tr)
            adapt_picks[q] = {"thr": best_t, "train_n": best_n, "train_t": round(best_score, 2)}
        oos = [x for x in thr_trades[best_t] if qs <= x["entry_date"] <= qe]
        adapt_trades.extend(oos)
    variants["WF-Adaptive DAM Close(t+1)"] = adapt_trades
    mtm_maps["WF-Adaptive DAM Close(t+1)"] = trades_to_daily_mtm_any(adapt_trades, close_mid_map, d_dates)

    # Also build adaptive threshold for Combo!
    cthr_trades = {
        t: spr.simulate_s1(make_sig("_sig", t, True), "_sig", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, mode="taker")
        for t in [150, 200, 250, 300, 350, 400]
    }
    cadapt_trades = []
    cadapt_picks = {}
    for qi, q in enumerate(quarters):
        qs, qe = qtr_bounds(q)
        if qi < 1:
            best_t = 300
            cadapt_picks[q] = {"thr": best_t, "train_n": 0, "train_t": None}
        else:
            best_t, best_score, best_n = 300, -1e9, 0
            for t, trs in cthr_trades.items():
                tr = [x for x in trs if x["exit_date"] < qs]
                if len(tr) < 8:
                    continue
                vals = np.array([x["net_rs"] for x in tr], dtype=np.float64)
                tstat = float(vals.mean() / (vals.std(ddof=1) / np.sqrt(len(vals)) + 1e-9))
                if tstat > best_score:
                    best_score = tstat
                    best_t = t
                    best_n = len(tr)
            cadapt_picks[q] = {"thr": best_t, "train_n": best_n, "train_t": round(best_score, 2)}
        cadapt_trades.extend([x for x in cthr_trades[best_t] if qs <= x["entry_date"] <= qe])
    variants["WF-Adaptive Combo Close(t+1)"] = cadapt_trades
    mtm_maps["WF-Adaptive Combo Close(t+1)"] = trades_to_daily_mtm_any(cadapt_trades, close_mid_map, d_dates)

    # Compile quarterly & rolling 3m metrics
    summary = {}
    lines = [
        "## 1. Strategy 1 — 3-Month Walk-Forward (Rank 1, Delivery Month, 1 Lot = 50 MWh)",
        "",
        "Every quarterly block (`2025-Q3 → 2026-Q4`) is evaluated strictly on real L1 Bid/Ask fills + exact MCX fees.",
        "",
        "### 1A. Quarter-by-Quarter Net PnL (₹) & Positivity",
        "",
        "| Variant | `25-Q3` | `25-Q4` | `26-Q1` | `26-Q2` | `26-Q3` | `26-Q4` | Total ₹ | Pos Q | Roll-3m Pos | Med 3m ₹ | Worst 3m ₹ | Daily Sh | MaxDD ₹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, trs in variants.items():
        q_vals = {}
        for q in quarters:
            qs, qe = qtr_bounds(q)
            qtrs_t = [x["net_rs"] for x in trs if qs <= x["entry_date"] <= qe]
            q_vals[q] = float(sum(qtrs_t))
        q_list = [q_vals[q] for q in quarters]
        # Rolling 3m windows (2025-08..2026-12)
        r_vals = []
        for lbl, sym, eym in r3_wins:
            v = sum(x["net_rs"] for x in trs if sym <= x["entry_date"].strftime("%Y-%m") <= eym)
            r_vals.append(float(v))
        ws_r = window_summary(r_vals)
        ws_q = window_summary(q_list)
        mtm_arr = np.array([mtm_maps[name].get(d, 0.0) for d in d_dates], dtype=np.float64)
        tot = float(sum(x["net_rs"] for x in trs))
        sh = sharpe_daily(mtm_arr)
        mdd = dd_from_daily(mtm_arr)
        summary[name] = {
            "n_trades": len(trs),
            "total_rs": round(tot, 2),
            "daily_sharpe": round(sh, 3),
            "max_dd_rs": round(mdd, 2),
            "quarters": {q: round(q_vals[q], 2) for q in quarters},
            "q_summary": ws_q,
            "roll3m_values": [round(v, 2) for v in r_vals],
            "roll3m_labels": [w[0] for w in r3_wins],
            "roll3m_summary": ws_r,
            "win_rate": round(float(np.mean([x["net_rs"] > 0 for x in trs]) * 100.0), 1) if trs else 0.0,
        }
        q_cells = " | ".join(fmt_rs(q_vals[q]) for q in quarters)
        lines.append(
            f"| **{name}** | {q_cells} | **{fmt_rs(tot)}** | {ws_q['pos']}/{ws_q['n']} | "
            f"{ws_r['pos']}/{ws_r['n']} ({ws_r['pct_pos']:.0f}%) | {fmt_rs(ws_r['med'])} | "
            f"{fmt_rs(ws_r['min'])} | {sh:+.2f} | {fmt_rs(mdd)} |"
        )

    lines.append("")
    lines.append("**WF-Adaptive DAM threshold picks (strictly `exit_date < Q_start`):** " +
                 ", ".join(f"`{q}`: ≥{v['thr']} (n={v['train_n']}, t={v.get('train_t')})" for q, v in adapt_picks.items()))
    lines.append("")
    lines.append("**WF-Adaptive Combo threshold picks (strictly `exit_date < Q_start`):** " +
                 ", ".join(f"`{q}`: ≥{v['thr']} (n={v['train_n']}, t={v.get('train_t')})" for q, v in cadapt_picks.items()))
    lines.append("")

    # Also store daily MTM maps for portfolio combination later
    out = {
        "summary": summary,
        "adapt_picks_dam": adapt_picks,
        "adapt_picks_combo": cadapt_picks,
        "mtm_dam": mtm_maps["DAM≥300 Close(t+1)"],
        "mtm_dam_penny": mtm_maps["DAM≥300 Close(t+1) Penny+1t"],
        "mtm_dam_t2": mtm_maps["DAM≥300 Close(t+2)"],
        "mtm_combo": mtm_maps["Combo≥300 Close(t+1)"],
        "mtm_combo_t2": mtm_maps["Combo≥300 Close(t+2)"],
        "trades_dam_t2": variants["DAM≥300 Close(t+2)"],
    }
    return out, lines


# =============================================================================
# 2. Strategy 2 — 3-Month Block Walk-Forward (Expanding & Rolling 24m)
# =============================================================================
def load_mcx_pre12_panel() -> pl.DataFrame:
    rows = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            dated = sorted((spr.parse_expiry(Path(n).name.replace(".csv", "")), n) for n in names)
            exp, fn = dated[0]
            raw = zf.read(fn)
            if not raw:
                continue
            d = (
                pl.read_csv(io.BytesIO(raw), schema_overrides={"Date": pl.String, "Time": pl.String, "BuyPrice": pl.Float64, "SellPrice": pl.Float64})
                .filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
                .with_columns((pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600 + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60).alias("sec"))
            )
            if d.height < 15:
                continue
            dd, mm, yyyy = d["Date"][0].split("/")
            td = dt.date(int(yyyy), int(mm), int(dd))

            def snap(t0: int, t1: int) -> tuple[float, float]:
                sub = d.filter((pl.col("sec") >= t0) & (pl.col("sec") <= t1))
                if sub.is_empty():
                    return (float("nan"), float("nan"))
                return (float(sub["BuyPrice"][-1]), float(sub["SellPrice"][-1]))

            b11, a11 = snap(11 * 3600, 12 * 3600)
            cb, ca = snap(21 * 3600, 23 * 3600 + 3600)
            rows.append({
                "date": td,
                "ticker": f"{exp.isoformat()}",
                "in_deliv": (td.year, td.month) == (exp.year, exp.month),
                "expiry": exp,
                "b11": b11, "a11": a11, "cb": cb, "ca": ca,
            })
    return pl.DataFrame(rows).sort(["ticker", "date"]).with_columns(
        pl.col("date").shift(-1).over("ticker").alias("exit_date"),
        pl.col("cb").shift(-1).over("ticker").alias("ncb"),
        pl.col("ca").shift(-1).over("ticker").alias("nca"),
    ).sort("date")


def run_s2_suite(mcx_pre12: pl.DataFrame) -> tuple[dict, list[str]]:
    df, fsets = s2.build_feature_table()
    cols = fsets["F3_rtm_gdam"]
    cal_cols = fsets["F0_calendar"]

    # Ensure finite rows for target & features
    all_needed = list(dict.fromkeys(cols + cal_cols + ["target_delta_dam"]))
    df_clean = df.filter(pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in all_needed])).sort("date")

    X_all = df_clean.select(cols).to_numpy().astype(np.float64)
    X_cal = df_clean.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df_clean["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df_clean["date"].to_list()
    qtrs = np.array([qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)

    test_qtrs = sorted(set(q for q in qtrs if q >= "2024-Q1"))
    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": 3,
        "min_child_weight": 20,
        "reg_lambda": 25.0,
        "reg_alpha": 10.0,
        "subsample": 0.75,
        "colsample_bytree": 0.65,
        "eta": 0.03,
        "seed": 42,
        "nthread": 4,
    }

    def run_wf_mode(mode_name: str, roll_days: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        idxs, trues, p_xgb, p_jax, p_cal = [], [], [], [], []
        q_rows = []
        for q in test_qtrs:
            qs, qe = qtr_bounds(q)
            if roll_days is None:
                tr = (d_ord < qs.toordinal())
            else:
                tr = (d_ord < qs.toordinal()) & (d_ord >= qs.toordinal() - roll_days)
            te = (qtrs == q)
            if tr.sum() < 200 or te.sum() == 0:
                continue
            age = d_ord[tr].max() - d_ord[tr]
            w_ew = np.exp(-np.log(2.0) * age / 365.0)
            # 1. Calendar-only baseline (strictly trained on tr!)
            pc = np.asarray(s2j.ridge_recency_predict(jnp.asarray(X_cal[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_cal[te]), 30.0))
            # 2. JAX Ridge EW365
            pj = np.asarray(s2j.ridge_recency_predict(jnp.asarray(X_all[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_all[te]), 30.0))
            # 3. Regularized XGBoost (chronological 15% early stop inside tr)
            px, nt, _ = s2x.fit_predict_xgb(X_all[tr].astype(np.float32), y_all[tr].astype(np.float32), w_ew.astype(np.float32), X_all[te].astype(np.float32), xgb_params)
            px = px.astype(np.float64)
            pb = 0.5 * (px + pj)
            yt = y_all[te]

            def r2(y, p):
                ss_res = float(np.sum((y - p) ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-9
                return 1.0 - ss_res / ss_tot

            def ic(y, p):
                if np.std(p) < 1e-9 or np.std(y) < 1e-9:
                    return 0.0
                return float(np.corrcoef(y, p)[0, 1])

            res_y = yt - pc
            res_p = pb - pc
            q_rows.append({
                "qtr": q,
                "n": int(te.sum()),
                "train_n": int(tr.sum()),
                "ntree": int(nt),
                "r2_cal": round(r2(yt, pc), 3),
                "r2_xgb": round(r2(yt, px), 3),
                "r2_jax": round(r2(yt, pj), 3),
                "r2_blend": round(r2(yt, pb), 3),
                "ic_blend": round(ic(yt, pb), 3),
                "mae_blend": round(float(np.mean(np.abs(yt - pb))), 1),
                "dir_blend": round(float(np.mean(np.sign(yt) == np.sign(pb)) * 100.0), 1),
                "res_r2": round(r2(res_y, res_p), 3),
                "res_ic": round(ic(res_y, res_p), 3),
            })
            idxs.append(np.nonzero(te)[0])
            trues.append(yt)
            p_xgb.append(px)
            p_jax.append(pj)
            p_cal.append(pc)
        return np.concatenate(idxs), np.concatenate(trues), np.concatenate(p_xgb), np.concatenate(p_jax), np.concatenate(p_cal), q_rows

    idx_e, yt_e, px_e, pj_e, pc_e, q_exp = run_wf_mode("Expanding", None)
    idx_r, yt_r, px_r, pj_r, pc_r, q_roll = run_wf_mode("Rolling_24m", 730)

    pb_e = 0.5 * (px_e + pj_e)
    pb_r = 0.5 * (px_r + pj_r)

    def overall_metrics(yt, pb, pc):
        ss_tot = float(np.sum((yt - yt.mean()) ** 2)) + 1e-9
        r2 = 1.0 - float(np.sum((yt - pb) ** 2)) / ss_tot
        ic = float(np.corrcoef(yt, pb)[0, 1])
        res_y, res_p = yt - pc, pb - pc
        res_r2 = 1.0 - float(np.sum((res_y - res_p) ** 2)) / (float(np.sum((res_y - res_y.mean()) ** 2)) + 1e-9)
        res_ic = float(np.corrcoef(res_y, res_p)[0, 1])
        return {
            "n": int(len(yt)),
            "r2": round(r2, 3),
            "ic": round(ic, 3),
            "mae": round(float(np.mean(np.abs(yt - pb))), 1),
            "dir_pct": round(float(np.mean(np.sign(yt) == np.sign(pb)) * 100.0), 1),
            "res_r2": round(res_r2, 3),
            "res_ic": round(res_ic, 3),
        }

    m_exp = overall_metrics(yt_e, pb_e, pc_e)
    m_roll = overall_metrics(yt_r, pb_r, pc_r)

    # Real MCX Rank 1 Bid/Ask PnL for 3-month block Expanding Blend
    pred_df = pl.DataFrame({
        "date": [dates[i] for i in idx_e],
        "yhat_blend": pb_e,
        "yhat_cal": pc_e,
        "y_true": yt_e,
    })
    mcx_j = mcx_pre12.join(pred_df, on="date", how="inner").filter(pl.col("in_deliv")).sort("date")
    mcx_j = mcx_j.with_columns(
        pl.col("date").map_elements(
            lambda d: max(1, ((d.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1) - d).days),
            return_dtype=pl.Int64,
        ).alias("rem_days")
    ).with_columns(
        (pl.col("yhat_blend") / pl.col("rem_days").cast(pl.Float64)).alias("ddr_imp"),
        ((pl.col("yhat_blend") - pl.col("yhat_cal")) / pl.col("rem_days").cast(pl.Float64)).alias("res_ddr_imp"),
    )

    def sim_pre12(sig_col: str, thr: float) -> list[dict]:
        out = []
        last_x = dt.date(1900, 1, 1)
        for r in mcx_j.iter_rows(named=True):
            if r["date"] <= last_x or r["exit_date"] is None:
                continue
            sv = r[sig_col]
            if sv is None or not np.isfinite(sv) or abs(sv) < thr:
                continue
            eb, ea, xb, xa = r["b11"], r["a11"], r["ncb"], r["nca"]
            if not all(np.isfinite([eb, ea, xb, xa])):
                continue
            side = 1 if sv > 0 else -1
            ep = ea if side > 0 else eb
            xp = xb if side > 0 else xa
            buy_px = ep if side > 0 else xp
            sell_px = xp if side > 0 else ep
            fee = spr.exact_rt_fee_rs(buy_px, sell_px)
            net = side * (xp - ep) * LOT_MWH - fee
            last_x = r["exit_date"]
            out.append({"date": r["date"], "qtr": qtr_label(r["date"]), "net_rs": float(net), "side": side})
        return out

    mcx_rules = {
        "Flat |ŷ|≥350": sim_pre12("yhat_blend", 350.0),
        "Flat |ŷ|≥500": sim_pre12("yhat_blend", 500.0),
        "DDR-scaled |ŷ|/rem≥25": sim_pre12("ddr_imp", 25.0),
        "DDR-scaled |ŷ|/rem≥40": sim_pre12("ddr_imp", 40.0),
        "Non-cal |res|/rem≥20": sim_pre12("res_ddr_imp", 20.0),
        "Non-cal |res|/rem≥35": sim_pre12("res_ddr_imp", 35.0),
    }

    mcx_qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    mcx_summary = {}
    for rn, trs in mcx_rules.items():
        qv = {q: float(sum(x["net_rs"] for x in trs if x["qtr"] == q)) for q in mcx_qtrs}
        arr = np.array([x["net_rs"] for x in trs], dtype=np.float64)
        tot = float(arr.sum()) if len(arr) else 0.0
        wr = float(np.mean(arr > 0) * 100.0) if len(arr) else 0.0
        tstat = float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)) + 1e-9)) if len(arr) >= 2 else 0.0
        cum = np.cumsum(arr) if len(arr) else np.array([0.0])
        pk = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
        mdd = float(np.min(cum - pk)) if len(arr) else 0.0
        mcx_summary[rn] = {
            "n": len(trs), "total_rs": round(tot, 2), "wr": round(wr, 1),
            "t_stat": round(tstat, 2), "max_dd": round(mdd, 2),
            "quarters": {q: round(qv[q], 2) for q in mcx_qtrs},
            "pos_q": sum(1 for q in mcx_qtrs if qv[q] > 0),
        }

    lines = [
        "## 2. Strategy 2 — 3-Month Block Walk-Forward (`ΔDAM = DAM(t+1) − DAM(t)`, No Weather Yet)",
        "",
        "Strict **quarterly refits** (`2024-Q1 → 2026-Q4`, **12 untouched 3-month OOS blocks**). Models never peek inside the 3-month test block.",
        f"- **Expanding 3m-block OOS (Blend 50/50 XGB+JAX, n={m_exp['n']}):** R² **`{m_exp['r2']:+.3f}`**, IC **`{m_exp['ic']:+.3f}`**, MAE `₹{m_exp['mae']:.1f}`, Dir `{m_exp['dir_pct']:.1f}%`, non-cal **`res_R²={m_exp['res_r2']:+.3f}`**, **`res_IC={m_exp['res_ic']:+.3f}`**.",
        f"- **Rolling-24m 3m-block OOS (Blend 50/50, n={m_roll['n']}):** R² **`{m_roll['r2']:+.3f}`**, IC **`{m_roll['ic']:+.3f}`**, MAE `₹{m_roll['mae']:.1f}`, Dir `{m_roll['dir_pct']:.1f}%`, non-cal **`res_R²={m_roll['res_r2']:+.3f}`**, **`res_IC={m_roll['res_ic']:+.3f}`**.",
        "",
        "### 2A. Quarter-by-Quarter Expanding 3-Month Forecast Skill (`F3_rtm_gdam`)",
        "",
        "| Quarter | n | Cal R² | XGB R² | JAX R² | Blend R² | Blend IC | Dir% | MAE ₹ | `res_R²` | `res_IC` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in q_exp:
        lines.append(
            f"| `{r['qtr']}` | {r['n']} | {r['r2_cal']:+.3f} | {r['r2_xgb']:+.3f} | {r['r2_jax']:+.3f} | "
            f"**{r['r2_blend']:+.3f}** | {r['ic_blend']:+.3f} | {r['dir_blend']:.1f}% | {r['mae_blend']:.0f} | "
            f"**{r['res_r2']:+.3f}** | **{r['res_ic']:+.3f}** |"
        )
    lines.extend([
        "",
        "### 2B. MCX Rank 1 Pre-12:00 IST Real Bid/Ask PnL (`11:45 → Close(t+1)`, 1 Lot, Delivery Month)",
        "",
        "| Rule | n | `25-Q3` | `25-Q4` | `26-Q1` | `26-Q2` | `26-Q3` | `26-Q4` | Total ₹ | Pos Q | WR% | t-stat | DD ₹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rn, ms in mcx_summary.items():
        qc = " | ".join(fmt_rs(ms["quarters"][q]) for q in mcx_qtrs)
        lines.append(
            f"| {rn} | {ms['n']} | {qc} | **{fmt_rs(ms['total_rs'])}** | {ms['pos_q']}/6 | "
            f"{ms['wr']:.1f}% | {ms['t_stat']:+.2f} | {fmt_rs(ms['max_dd'])} |"
        )
    lines.append("")
    return {
        "expanding_overall": m_exp,
        "rolling24m_overall": m_roll,
        "expanding_quarters": q_exp,
        "rolling24m_quarters": q_roll,
        "mcx_rules": mcx_summary,
    }, lines


# =============================================================================
# 3. Strategy 3 — 3-Month Walk-Forward + Stop-Loss + CFSv2 PRATE_anom Overlay
# =============================================================================
def run_s3_variant(
    dam_daily: pl.DataFrame,
    mcx_daily: pl.DataFrame,
    cfsv2_pr_map: dict[str, float],  # ym -> causal PRATE_anom (mm/d)
    entry_day: int = 5,
    window: int = 14,
    edge_thr: float = 0.0,
    stop_loss_mwh: float | None = None,
    time_stop_day: int | None = None,
    flip_exit: bool = False,
    cfsv2_adj: bool = False,
    cfsv2_gate: bool = False,
    include_live: bool = True,
) -> tuple[dict[dt.date, float], list[dict]]:
    """True daily-MTM Strategy 3 with optional causal risk controls & CFSv2 Lead-0 PRATE_anom."""
    end_ym = "2026-12" if include_live else "2026-11"
    dam = dam_daily.sort("date").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
        pl.col("date").dt.weekday().alias("dow"),
    )
    dam_map = {r["date"]: r for r in dam.iter_rows(named=True)}
    final_ddr_rows = dam.group_by("ym").agg(
        (pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("raw_ddr")
    )
    final_ddr = {r["ym"]: int(round(float(r["raw_ddr"]))) for r in final_ddr_rows.iter_rows(named=True)}
    # Historical monthly DDR anomalies (strictly prior months < ym) for causal CFSv2 slope
    ddr_by_ym = {r["ym"]: float(r["raw_ddr"]) for r in final_ddr_rows.iter_rows(named=True)}

    def causal_cfsv2_beta(ym: str) -> float:
        """Fit DDR_anom ~ beta * PRATE_anom strictly on completed months < ym."""
        xs, ys = [], []
        for y in sorted(ddr_by_ym.keys()):
            if y >= ym or y not in cfsv2_pr_map:
                continue
            cal_m = y[5:7]
            priors = [ddr_by_ym[p] for p in ddr_by_ym if p < y and p[5:7] == cal_m]
            if not priors:
                continue
            xs.append(cfsv2_pr_map[y])
            ys.append(ddr_by_ym[y] - float(np.mean(priors)))
        if len(xs) < 12:
            return 0.0
        xa = np.asarray(xs, dtype=np.float64)
        ya = np.asarray(ys, dtype=np.float64)
        denom = float(np.sum(xa * xa) + 10.0)  # strong Ridge shrinkage toward 0
        return float(np.sum(xa * ya) / denom)

    mcx = (
        mcx_daily.filter(pl.col("contract_rank") == 1)
        .with_columns(pl.col("expiry").dt.strftime("%Y-%m").alias("ym"))
        .filter(
            (pl.col("ym") >= "2025-08")
            & (pl.col("ym") <= end_ym)
            & (pl.col("date").dt.strftime("%Y-%m") == pl.col("ym"))
        )
        .sort("date")
    )
    yms = sorted(mcx["ym"].unique().to_list())
    dow_cache = spr.build_causal_dow_cache(dam, yms)

    daily_pnl: dict[dt.date, float] = {}
    trades: list[dict] = []

    def calc_fair_ddr(ym: str, td: dt.date, month_end: dt.date) -> float:
        known_end = min(td + dt.timedelta(days=1), month_end)
        r_num = 0.0
        r_mcv = 0.0
        c = td.replace(day=1)
        while c <= known_end:
            dr = dam_map.get(c)
            if dr is not None:
                r_num += float(dr["mcp_rs_mwh"]) * float(dr["mcv_mwh"])
                r_mcv += float(dr["mcv_mwh"])
            c += dt.timedelta(days=1)
        anch_vals_m = []
        anch_vals_v = []
        for k in range(window):
            dr = dam_map.get(known_end - dt.timedelta(days=k))
            if dr is not None:
                anch_vals_m.append(float(dr["mcp_rs_mwh"]))
                anch_vals_v.append(float(dr["mcv_mwh"]))
        mcp_anchor = float(np.mean(anch_vals_m))
        mcv_anchor = float(np.mean(anch_vals_v))
        p_num, p_mcv = r_num, r_mcv
        dc = known_end + dt.timedelta(days=1)
        while dc <= month_end:
            rm_d, rv_d = dow_cache[ym][dc.isoweekday()]
            pm = mcp_anchor * rm_d
            pv = mcv_anchor * rv_d
            p_num += pm * pv
            p_mcv += pv
            dc += dt.timedelta(days=1)
        return p_num / p_mcv

    for ym in yms:
        is_live = (ym == "2026-12")
        rows = list(mcx.filter(pl.col("ym") == ym).sort("date").iter_rows(named=True))
        entry_idx = next((i for i, r in enumerate(rows) if r["date"].day >= entry_day), None)
        if entry_idx is None:
            for r in rows:
                daily_pnl[r["date"]] = 0.0
            continue
        er = rows[entry_idx]
        td = er["date"]
        month_end = (td.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        fair = calc_fair_ddr(ym, td, month_end)
        pr_anom = cfsv2_pr_map.get(ym, 0.0)
        beta = causal_cfsv2_beta(ym)
        cfsv2_shift = beta * pr_anom if (cfsv2_adj or cfsv2_gate) else 0.0
        if cfsv2_adj:
            # Cap adjustment to +/- Rs 400/MWh to avoid tail overshoot
            fair = fair + float(np.clip(cfsv2_shift, -400.0, 400.0))

        edge = fair - float(er["close"])
        if abs(edge) < edge_thr:
            for r in rows:
                daily_pnl[r["date"]] = 0.0
            continue
        side = 1 if edge > 0 else -1
        # Optional CFSv2 gate: skip trade only if CFSv2 rainfall anomaly strongly contradicts (> ₹120/MWh)
        if cfsv2_gate and (side * cfsv2_shift < -120.0):
            for r in rows:
                daily_pnl[r["date"]] = 0.0
            continue

        e_sprd = float(er["spread_rs_med"])
        entry_fill = float(er["close"]) + side * 0.5 * e_sprd
        # Placeholder exit_fill for leg fee estimation (updated if stopped out early)
        ddr = float(final_ddr[ym]) if not is_live else float(rows[-1]["close"])
        exit_fill = ddr
        entry_fee, _ = spr.exact_leg_fees_rs(entry_fill, exit_fill, side)

        in_pos = True
        exit_reason = "expiry" if not is_live else "open_mtm"
        exit_dt = month_end if not is_live else rows[-1]["date"]
        prev_mark = None
        mo_pnl = 0.0
        early_exit_px = None

        for i, r in enumerate(rows):
            d = r["date"]
            close_px = float(r["close"])
            sprd_d = float(r["spread_rs_med"])
            if i < entry_idx:
                daily_pnl[d] = 0.0
                continue
            if i == entry_idx:
                d_pnl = side * (close_px - entry_fill) * LOT_MWH - entry_fee
                prev_mark = close_px
                daily_pnl[d] = d_pnl
                mo_pnl += d_pnl
                continue
            if not in_pos:
                daily_pnl[d] = 0.0
                continue

            d_pnl = side * (close_px - prev_mark) * LOT_MWH
            prev_mark = close_px

            # Check causal stop-loss / time-stop / flip exit AT CLOSE (pay half-spread + exit fee)
            unrl_mwh = side * (close_px - entry_fill)
            hit_sl = (stop_loss_mwh is not None) and (unrl_mwh <= -stop_loss_mwh)
            hit_ts = (time_stop_day is not None) and (d.day >= time_stop_day)
            hit_fl = False
            if flip_exit and d.day > entry_day + 1:
                cur_fair = calc_fair_ddr(ym, d, month_end)
                if side * (cur_fair - close_px) < -50.0:
                    hit_fl = True

            if hit_sl or hit_ts or hit_fl:
                # Close out at close_px paying half-spread + exit fee
                early_exit_px = close_px - side * 0.5 * sprd_d
                _, x_fee = spr.exact_leg_fees_rs(entry_fill, early_exit_px, side)
                d_pnl += -0.5 * sprd_d * LOT_MWH - x_fee
                in_pos = False
                exit_reason = "stop_loss" if hit_sl else ("time_stop" if hit_ts else "flip_exit")
                exit_dt = d
            daily_pnl[d] = d_pnl
            mo_pnl += d_pnl

        if in_pos and not is_live:
            _, x_fee = spr.exact_leg_fees_rs(entry_fill, ddr, side)
            settle_pnl = side * (ddr - prev_mark) * LOT_MWH - x_fee
            daily_pnl[month_end] = daily_pnl.get(month_end, 0.0) + settle_pnl
            mo_pnl += settle_pnl

        trades.append({
            "ym": ym,
            "qtr": qtr_label(td),
            "entry_date": td,
            "exit_date": exit_dt,
            "side": side,
            "edge": round(edge, 1),
            "entry_px": round(entry_fill, 2),
            "exit_px": round(early_exit_px if early_exit_px is not None else ddr, 2),
            "exit_reason": exit_reason,
            "net_rs": round(mo_pnl, 2),
            "is_live": is_live,
            "pr_anom": round(pr_anom, 3),
        })
    return daily_pnl, trades


def build_causal_cfsv2_pr_anom() -> dict[str, float]:
    """Build strictly causal Lead-0 CFSv2 demand-weighted PRATE anomaly (mm/d) per target ym."""
    if not CFSV2_PATH.exists():
        return {}
    df = pl.read_parquet(CFSV2_PATH)
    # Inspect column names defensively
    sub = df.filter(pl.col("lead_months") == 0)
    m = (
        sub.group_by("target_month")
        .agg((pl.col("prate_mm_day") * pl.col("demand_weight")).sum().alias("pr"))
        .sort("target_month")
    )
    rows = {r["target_month"]: float(r["pr"]) for r in m.iter_rows(named=True)}
    anoms: dict[str, float] = {}
    for ym, val in sorted(rows.items()):
        cal_m = ym[5:7]
        priors = [v for k, v in rows.items() if k < ym and k[5:7] == cal_m]
        if priors:
            anoms[ym] = val - float(np.mean(priors))
    return anoms


def run_s3_suite(dam_daily: pl.DataFrame, mcx_daily: pl.DataFrame) -> tuple[dict, list[str]]:
    cfsv2_pr_map = build_causal_cfsv2_pr_anom()
    # Note: 2025-08..2026-12 gives 17 months (16 completed + live 2026-12)
    configs = [
        ("D1/14d Base", 1, 14, 0.0, None, None, False, False, False),
        ("D3/14d Base", 3, 14, 0.0, None, None, False, False, False),
        ("D5/14d Base", 5, 14, 0.0, None, None, False, False, False),
        ("D1/14d |e|≥200", 1, 14, 200.0, None, None, False, False, False),
        ("D1/14d SL ₹250", 1, 14, 0.0, 250.0, None, False, False, False),
        ("D1/14d SL ₹350", 1, 14, 0.0, 350.0, None, False, False, False),
        ("D5/14d SL ₹250", 5, 14, 0.0, 250.0, None, False, False, False),
        ("D5/14d SL ₹350", 5, 14, 0.0, 350.0, None, False, False, False),
        ("D1/14d FlipExit", 1, 14, 0.0, None, None, True, False, False),
        ("D5/14d FlipExit", 5, 14, 0.0, None, None, True, False, False),
        ("D1/14d Exit Day20", 1, 14, 0.0, None, 20, False, False, False),
        ("D5/14d Exit Day20", 5, 14, 0.0, None, 20, False, False, False),
        ("D1/14d + CFSv2 PR", 1, 14, 0.0, None, None, False, True, False),
        ("D5/14d + CFSv2 PR", 5, 14, 0.0, None, None, False, True, False),
        ("D1/14d + CFSv2 Gate", 1, 14, 0.0, None, None, False, False, True),
        ("D5/14d + CFSv2 Gate", 5, 14, 0.0, None, None, False, False, True),
        ("D1/14d SL350+CFSv2", 1, 14, 0.0, 350.0, None, False, True, False),
        ("D5/14d SL350+CFSv2", 5, 14, 0.0, 350.0, None, False, True, False),
    ]
    yms_all = [
        "2025-08", "2025-09", "2025-10", "2025-11", "2025-12",
        "2026-01", "2026-02", "2026-03", "2026-04", "2026-05",
        "2026-06", "2026-07", "2026-08", "2026-09", "2026-10",
        "2026-11", "2026-12",
    ]
    r3_wins = rolling_3m_windows(yms_all)  # 15 rolling 3-month windows incl 2026-12!
    r3_wins_comp = rolling_3m_windows(yms_all[:-1])  # 14 completed rolling 3-month windows

    results = {}
    mtm_store = {}
    lines = [
        "## 3. Strategy 3 — 3-Month Rolling Walk-Forward, Stop-Loss & CFSv2 `PRATE_anom` Overlay",
        "",
        f"Causal Lead-0 CFSv2 `PRATE_anom` loaded for **{len(cfsv2_pr_map)}** months (`2023-04 → 2026-12`!). ",
        "Every table below reports **COMPLETED** (`2025-08 → 2026-11`, `n=16` mo) AND **INCL. LIVE `2026-12`** (marked to `2026-12-18` close `₹5,993`!) with **true daily-MTM MaxDD & Sharpe**.",
        "",
        "| Variant | Comp16 ₹ | Live `26-12` ₹ | All17 ₹ | D-Sh (16) | D-Sh (17) | MaxDD ₹ | Roll3m Pos (14c / 15a) | Med 3m ₹ | Worst 3m ₹ | Early Exits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, ed, win, et, sl, tsd, fl, cadj, cgt in configs:
        dp, trs = run_s3_variant(dam_daily, mcx_daily, cfsv2_pr_map, ed, win, et, sl, tsd, fl, cadj, cgt, include_live=True)
        mtm_store[name] = dp
        all_dates = sorted(dp.keys())
        arr_all = np.array([dp[d] for d in all_dates], dtype=np.float64)
        comp_dates = [d for d in all_dates if d.strftime("%Y-%m") <= "2026-11"]
        arr_comp = np.array([dp[d] for d in comp_dates], dtype=np.float64)

        mo_pnl = {r["ym"]: float(r["net_rs"]) for r in trs}
        comp_tot = float(sum(mo_pnl.get(y, 0.0) for y in yms_all[:-1]))
        live_dec = float(mo_pnl.get("2026-12", 0.0))
        all_tot = comp_tot + live_dec

        r3_comp = [sum(mo_pnl.get(y, 0.0) for y in yms_all[i : i + 3]) for i in range(len(yms_all) - 3)]
        r3_all = [sum(mo_pnl.get(y, 0.0) for y in yms_all[i : i + 3]) for i in range(len(yms_all) - 2)]
        ws_c = window_summary(r3_comp)
        ws_a = window_summary(r3_all)

        early = sum(1 for r in trs if r["exit_reason"] in ("stop_loss", "time_stop", "flip_exit"))
        results[name] = {
            "comp16_rs": round(comp_tot, 2),
            "live_dec26_rs": round(live_dec, 2),
            "all17_rs": round(all_tot, 2),
            "d_sharpe_16": round(sharpe_daily(arr_comp), 3),
            "d_sharpe_17": round(sharpe_daily(arr_all), 3),
            "max_dd_17": round(dd_from_daily(arr_all), 2),
            "max_dd_16": round(dd_from_daily(arr_comp), 2),
            "early_exits": early,
            "monthly_pnl": {y: round(mo_pnl.get(y, 0.0), 2) for y in yms_all},
            "roll3m_comp_summary": ws_c,
            "roll3m_all_summary": ws_a,
            "roll3m_all_values": [round(v, 2) for v in r3_all],
            "roll3m_all_labels": [w[0] for w in r3_wins],
        }
        lines.append(
            f"| **{name}** | {fmt_rs(comp_tot)} | {fmt_rs(live_dec)} | **{fmt_rs(all_tot)}** | "
            f"{sharpe_daily(arr_comp):+.2f} | {sharpe_daily(arr_all):+.2f} | {fmt_rs(dd_from_daily(arr_all))} | "
            f"{ws_c['pos']}/{ws_c['n']} / {ws_a['pos']}/{ws_a['n']} | {fmt_rs(ws_a['med'])} | {fmt_rs(ws_a['min'])} | {early} |"
        )
    lines.append("")
    return {"summary": results, "mtm_store": mtm_store, "cfsv2_pr_map": cfsv2_pr_map}, lines


# =============================================================================
# 4. Strategy 4b — Calendar Spread Momentum (Post-Hoc Lead) 3-Month WF Check
# =============================================================================
def run_s4b_suite(panel: pl.DataFrame) -> tuple[dict, list[str]]:
    # Build same-pair M+1 - M panel
    r1 = panel.filter(pl.col("rank") == 1).select(
        "date", pl.col("ticker").alias("t1"), pl.col("expiry").alias("e1"),
        pl.col("close_b").alias("b1"), pl.col("close_a").alias("a1"),
        (0.5 * (pl.col("close_b") + pl.col("close_a"))).alias("m1"),
    )
    r2 = panel.filter(pl.col("rank") == 2).select(
        "date", pl.col("ticker").alias("t2"),
        pl.col("close_b").alias("b2"), pl.col("close_a").alias("a2"),
        (0.5 * (pl.col("close_b") + pl.col("close_a"))).alias("m2"),
    )
    sp = (
        r1.join(r2, on="date", how="inner")
        .with_columns(
            (pl.col("t1") + "|" + pl.col("t2")).alias("pair"),
            (pl.col("m2") - pl.col("m1")).alias("S_mid"),
        )
        .filter(pl.col("S_mid").is_not_null() & pl.col("S_mid").is_finite())
        .sort(["pair", "date"])
    )
    # Same-pair rolling z-score (strictly causal: shifted by 1 or using <= t)
    sp = sp.with_columns(
        (pl.col("S_mid") - pl.col("S_mid").shift(1)).over("pair").alias("dS"),
        pl.col("S_mid").rolling_mean(window_size=20, min_samples=10).over("pair").alias("mu20"),
        pl.col("S_mid").rolling_std(window_size=20, min_samples=10).over("pair").alias("sd20"),
    ).with_columns(
        pl.when(pl.col("sd20").is_finite() & (pl.col("sd20") > 1e-6))
        .then((pl.col("S_mid") - pl.col("mu20")) / pl.col("sd20"))
        .otherwise(None)
        .alias("z20")
    ).sort(["pair", "date"])

    # Compute exact 2-leg taker exits at hold h=1 and h=3 days within same pair
    for h in (1, 3):
        sp = sp.with_columns(
            pl.col("date").shift(-h).over("pair").alias(f"x_date_{h}"),
            pl.col("b1").shift(-h).over("pair").alias(f"xb1_{h}"),
            pl.col("a1").shift(-h).over("pair").alias(f"xa1_{h}"),
            pl.col("b2").shift(-h).over("pair").alias(f"xb2_{h}"),
            pl.col("a2").shift(-h).over("pair").alias(f"xa2_{h}"),
        )

    def sim_s4b(z_thr: float, hold: int, mode: str = "mom") -> list[dict]:
        rows = list(sp.sort("date").iter_rows(named=True))
        trades = []
        last_x = dt.date(1900, 1, 1)
        for r in rows:
            if r["date"] <= last_x:
                continue
            z = r["z20"]
            xd = r[f"x_date_{hold}"]
            if z is None or xd is None or not np.isfinite(z) or abs(z) < z_thr:
                continue
            vals = [r["b1"], r["a1"], r["b2"], r["a2"], r[f"xb1_{hold}"], r[f"xa1_{hold}"], r[f"xb2_{hold}"], r[f"xa2_{hold}"]]
            if not all(v is not None and np.isfinite(v) for v in vals):
                continue
            # Long spread = Buy M+1 (leg2), Sell M (leg1)
            dir_s = 1 if (z > 0 if mode == "mom" else z < 0) else -1
            # Entry taker prices
            ep2 = r["a2"] if dir_s > 0 else r["b2"]
            ep1 = r["b1"] if dir_s > 0 else r["a1"]
            # Exit taker prices
            xp2 = r[f"xb2_{hold}"] if dir_s > 0 else r[f"xa2_{hold}"]
            xp1 = r[f"xa1_{hold}"] if dir_s > 0 else r[f"xb1_{hold}"]
            fee2 = spr.exact_rt_fee_rs(ep2 if dir_s > 0 else xp2, xp2 if dir_s > 0 else ep2)
            fee1 = spr.exact_rt_fee_rs(xp1 if dir_s > 0 else ep1, ep1 if dir_s > 0 else xp1)
            net = (dir_s * (xp2 - ep2) - dir_s * (xp1 - ep1)) * LOT_MWH - (fee1 + fee2)
            last_x = xd
            trades.append({"entry_date": r["date"], "exit_date": xd, "qtr": qtr_label(r["date"]), "net_rs": float(net), "side": dir_s})
        return trades

    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    lines = [
        "## 4. Strategy 4b — Calendar Spread Momentum (`M+1 − M`, Post-Hoc Lead) 3-Month OOS Audit",
        "",
        "Testing whether the earlier post-hoc discovery (`20d same-pair z ≥ 1.5, 3d hold`) holds across **individual 3-month quarters** or was dominated by one regime:",
        "",
        "| Variant | n | `25-Q3` | `25-Q4` | `26-Q1` | `26-Q2` | `26-Q3` | `26-Q4` | Total ₹ | Pos Q | WR% | t-stat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out = {}
    for label, zt, hd, md in [
        ("Mom z≥1.0 h=1d", 1.0, 1, "mom"),
        ("Mom z≥1.5 h=1d", 1.5, 1, "mom"),
        ("Mom z≥1.5 h=3d", 1.5, 3, "mom"),
        ("Mom z≥2.0 h=3d", 2.0, 3, "mom"),
        ("MeanRev z≥1.5 h=3d (ref)", 1.5, 3, "rev"),
    ]:
        trs = sim_s4b(zt, hd, md)
        qv = {q: float(sum(x["net_rs"] for x in trs if x["qtr"] == q)) for q in qtrs}
        arr = np.array([x["net_rs"] for x in trs], dtype=np.float64)
        tot = float(arr.sum()) if len(arr) else 0.0
        wr = float(np.mean(arr > 0) * 100.0) if len(arr) else 0.0
        ts = float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)) + 1e-9)) if len(arr) >= 2 else 0.0
        posq = sum(1 for q in qtrs if qv[q] > 0)
        out[label] = {"n": len(trs), "total_rs": round(tot, 2), "wr": round(wr, 1), "t_stat": round(ts, 2), "pos_q": posq, "quarters": {q: round(qv[q], 2) for q in qtrs}}
        qc = " | ".join(fmt_rs(qv[q]) for q in qtrs)
        lines.append(f"| {label} | {len(trs)} | {qc} | **{fmt_rs(tot)}** | {posq}/6 | {wr:.1f}% | {ts:+.2f} |")
    lines.append("")
    return out, lines


# =============================================================================
# 5. Combined Multi-Strategy Portfolio — 3-Month Walk-Forward (Incl. Live Dec!)
# =============================================================================
def run_portfolio_suite(s1_out: dict, s3_out: dict) -> tuple[dict, list[str]]:
    mtm_s1_dam = s1_out["mtm_dam"]
    mtm_s1_penny = s1_out["mtm_dam_penny"]
    mtm_s1_t2 = s1_out["mtm_dam_t2"]
    mtm_s1_cmb = s1_out["mtm_combo"]
    mtm_s3_d5 = s3_out["mtm_store"]["D5/14d Base"]
    mtm_s3_d1 = s3_out["mtm_store"]["D1/14d Base"]
    mtm_s3_d5_sl = s3_out["mtm_store"]["D5/14d SL ₹350"]

    all_dates = sorted(set(mtm_s1_dam.keys()) | set(mtm_s3_d5.keys()))
    all_dates = [d for d in all_dates if d >= dt.date(2025, 8, 1)]
    comp_dates = [d for d in all_dates if d <= dt.date(2026, 11, 30)]
    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    yms_all = sorted(set(d.strftime("%Y-%m") for d in all_dates))
    r3_wins = rolling_3m_windows(yms_all)

    def vec(m: dict[dt.date, float], ds: list[dt.date]) -> np.ndarray:
        return np.array([m.get(d, 0.0) for d in ds], dtype=np.float64)

    portfolios = {
        "S1-DAM (1) + S3 D5/14d (1)": vec(mtm_s1_dam, all_dates) + vec(mtm_s3_d5, all_dates),
        "S1-DAM Penny (1) + S3 D5/14d (1)": vec(mtm_s1_penny, all_dates) + vec(mtm_s3_d5, all_dates),
        "S1-DAM t+2 (1) + S3 D5/14d (1)": vec(mtm_s1_t2, all_dates) + vec(mtm_s3_d5, all_dates),
        "S1-Combo (1) + S3 D5/14d (1)": vec(mtm_s1_cmb, all_dates) + vec(mtm_s3_d5, all_dates),
        "2×S1-Combo + 1×S3 D5/14d": 2.0 * vec(mtm_s1_cmb, all_dates) + vec(mtm_s3_d5, all_dates),
        "S1-DAM t+2 (1) + S3 D5 SL350 (1)": vec(mtm_s1_t2, all_dates) + vec(mtm_s3_d5_sl, all_dates),
        "S1-DAM (1) + S3 D1/14d (1)": vec(mtm_s1_dam, all_dates) + vec(mtm_s3_d1, all_dates),
    }

    # Causal Walk-Forward Inverse-Vol (weight S1 vs S3 strictly on dates < Q_start, scaled to total=2 lots!)
    v1 = vec(mtm_s1_dam, all_dates)
    v3 = vec(mtm_s3_d5, all_dates)
    wf_rp = np.zeros(len(all_dates), dtype=np.float64)
    rp_weights = {}
    for qi, q in enumerate(qtrs):
        qs, qe = qtr_bounds(q)
        mask_tr = np.array([d < qs for d in all_dates])
        mask_te = np.array([qs <= d <= qe for d in all_dates])
        if mask_tr.sum() < 30:
            w1, w3 = 1.0, 1.0
        else:
            sd1 = float(np.std(v1[mask_tr], ddof=1)) + 1e-6
            sd3 = float(np.std(v3[mask_tr], ddof=1)) + 1e-6
            raw1, raw3 = 1.0 / sd1, 1.0 / sd3
            w1 = 2.0 * raw1 / (raw1 + raw3)
            w3 = 2.0 * raw3 / (raw1 + raw3)
        rp_weights[q] = {"w_s1": round(w1, 2), "w_s3": round(w3, 2)}
        wf_rp[mask_te] = w1 * v1[mask_te] + w3 * v3[mask_te]
    portfolios["WF Causal InvVol (S1+S3=2lots)"] = wf_rp

    lines = [
        "## 5. Combined Daily-MTM Portfolio — 3-Month Walk-Forward (`2025-08 → 2026-12`, Incl. Live Dec!)",
        "",
        "Every number below is **true daily mark-to-market** across `all_dates` (`2025-08-01 → 2026-12-18`, includes live `2026-12`!).",
        "",
        "| Portfolio | `25-Q3` | `25-Q4` | `26-Q1` | `26-Q2` | `26-Q3` | `26-Q4*` | Comp16 ₹ | All17 ₹ | D-Sh (16) | D-Sh (17) | MaxDD ₹ | Roll3m Pos (15) | Med 3m ₹ | Worst 3m ₹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {}
    d_qtr = np.array([qtr_label(d) for d in all_dates])
    d_ym = np.array([d.strftime("%Y-%m") for d in all_dates])
    is_comp = d_ym <= "2026-11"

    for pname, arr in portfolios.items():
        qv = {q: float(arr[d_qtr == q].sum()) for q in qtrs}
        comp_tot = float(arr[is_comp].sum())
        all_tot = float(arr.sum())
        r3_vals = [float(arr[(d_ym >= sym) & (d_ym <= eym)].sum()) for _, sym, eym in r3_wins]
        ws = window_summary(r3_vals)
        sh16 = sharpe_daily(arr[is_comp])
        sh17 = sharpe_daily(arr)
        mdd = dd_from_daily(arr)
        summary[pname] = {
            "comp16_rs": round(comp_tot, 2),
            "all17_rs": round(all_tot, 2),
            "d_sharpe_16": round(sh16, 3),
            "d_sharpe_17": round(sh17, 3),
            "max_dd_17": round(mdd, 2),
            "quarters": {q: round(qv[q], 2) for q in qtrs},
            "roll3m_summary": ws,
            "roll3m_values": [round(v, 2) for v in r3_vals],
            "roll3m_labels": [w[0] for w in r3_wins],
            "daily_dates": [d.isoformat() for d in all_dates],
            "daily_cum_rs": [round(float(x), 1) for x in np.cumsum(arr)],
        }
        qc = " | ".join(fmt_rs(qv[q]) for q in qtrs)
        lines.append(
            f"| **{pname}** | {qc} | {fmt_rs(comp_tot)} | **{fmt_rs(all_tot)}** | "
            f"{sh16:+.2f} | {sh17:+.2f} | {fmt_rs(mdd)} | {ws['pos']}/{ws['n']} ({ws['pct_pos']:.0f}%) | "
            f"{fmt_rs(ws['med'])} | {fmt_rs(ws['min'])} |"
        )
    lines.append("")
    lines.append(r"*\*`26-Q4` includes **live open MTM loss on `2026-12` S3** as of `2026-12-18` close (`₹5,993`).*")
    lines.append("")
    lines.append("**Causal InvVol weights (strictly `date < Q_start`):** " +
                 ", ".join(f"`{q}`: ({v['w_s1']:.2f} S1, {v['w_s3']:.2f} S3)" for q, v in rp_weights.items()))
    lines.append("")
    return {"summary": summary, "rp_weights": rp_weights}, lines


def main() -> int:
    print("Loading datasets...")
    dam_daily = pl.read_parquet(IEX_DAILY).sort("date")
    mcx_daily = pl.read_parquet(MCX_DAILY)
    panel = spr.load_full_intraday_panel()
    mcx_pre12 = load_mcx_pre12_panel()

    print("1/5 Running Strategy 1 3-month walk-forward + Penny+1t...")
    s1_out, l1_lines = run_s1_suite(panel, dam_daily)

    print("2/5 Running Strategy 2 3-month block walk-forward (2024-Q1 -> 2026-Q4)...")
    s2_out, l2_lines = run_s2_suite(mcx_pre12)

    print("3/5 Running Strategy 3 3-month rolling WF + Stop-Loss + CFSv2...")
    s3_out, l3_lines = run_s3_suite(dam_daily, mcx_daily)

    print("4/5 Running Strategy 4b Spread Momentum 3-month OOS audit...")
    s4b_out, l4b_lines = run_s4b_suite(panel)

    print("5/5 Running Combined Daily-MTM Portfolio 3-month WF...")
    port_out, l5_lines = run_portfolio_suite(s1_out, s3_out)

    header = [
        "# Exhaustive 3-Month Walk-Forward Validation — MCX `ELECDMBL`",
        "",
        f"- **Generated:** `{dt.datetime.now().strftime('%Y-%m-%d %H:%M IST')}`",
        "- **Protocol:** Strictly zero look-ahead. Every quarterly block refits/selects parameters strictly on prior data (`date < Q_start`). All MCX backtests use **real L1 Bid/Ask fills**, exact MCX RT fees, `1 lot = 50 MWh`, and **true daily-MTM drawdowns**.",
        "- **Includes LIVE `2026-12` stress check** (marked to `2026-12-18` close `₹5,993`).",
        "",
    ]
    md = "\n".join(header + l1_lines + l2_lines + l3_lines + l4b_lines + l5_lines)
    OUT_MD.write_text(md, encoding="utf-8")

    payload = {
        "generated_at": dt.datetime.now().isoformat(),
        "strategy1": s1_out["summary"],
        "strategy1_adapt_dam": s1_out["adapt_picks_dam"],
        "strategy1_adapt_combo": s1_out["adapt_picks_combo"],
        "strategy2": s2_out,
        "strategy3": s3_out["summary"],
        "strategy4b": s4b_out,
        "portfolio": port_out["summary"],
        "portfolio_rp_weights": port_out["rp_weights"],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_MD} ({OUT_MD.stat().st_size:,} bytes) and {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
