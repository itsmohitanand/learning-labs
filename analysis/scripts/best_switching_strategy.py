#!/usr/bin/env python3
"""Optimal 1-Lot / 2-Lot / 3-Lot Strategy Switching Study (Realistic Spread + Fees + Daily MTM).

Tests whether switching strategies every ~5 days / intra-month (or unifying S2v2 -> S1(t+2)
on a SINGLE lot!) beats static strategies on:
  - Total Net PnL (All 17m incl. live 2026-12 AND Comp 16m)
  - Daily Sharpe & Max Drawdown (true daily MTM)
  - Last 6M & Last 3M (decay check!)
  - Rolling 3M window positivity (15 windows)
  - Return on estimated 20% margin (~Rs 45k-50k/lot)

STRICT ZERO LOOK-AHEAD, real L1 Bid/Ask fills, exact MCX fees, NO pandas.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import jax
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_portfolio_and_robustness as spr
import stress_test_s2v2_and_3m as st
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
LOT_MWH = 50.0


def fmt_rs(v: float) -> str:
    s = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{s}₹{abs(v):,.0f}"


def sim_unified_s2_s1_1lot(
    mcx_df: pl.DataFrame,
    s2_col: str = "s2_09",
    s2_thr: float = 350.0,
    s1_thr: float = 300.0,
    exit_kind: str = "p2_close",
    skip_dte_le: int = -1,
    only_dom_le: int = 31,
) -> list[dict]:
    """MAX 1 LOT EVER OPEN!
    Each flat delivery-month trading day t:
      1) At 11:45 IST, if |s2| >= s2_thr: enter 1 lot (taker) in sign(s2).
         At 14:00 IST, when actual DAM(t+1) prints:
           - If |dam_chg_1d| >= s1_thr and OPPOSES s2 -> flip at 14:00 to sign(dam_chg_1d) and hold to exit_kind!
           - Otherwise hold our 11:45 entry to exit_kind!
      2) Else (no S2 signal at 11:45): at 14:00 IST, if |dam_chg_1d| >= s1_thr -> enter 1 lot in sign(dam_chg_1d) and hold to exit_kind!
    """
    xb_c, xa_c, xd_c = ("p2_cb", "p2_ca", "d_p2") if exit_kind == "p2_close" else ("p1_cb", "p1_ca", "d_p1")
    trades: list[dict] = []
    last_x = (-1, -1, -1, -1, -1)
    for r in mcx_df.sort("date").iter_rows(named=True):
        if not r["in_deliv"]:
            continue
        ed = r["date"]
        if ed.day > only_dom_le:
            continue
        dte = r["dte"]
        if dte is not None and dte <= skip_dte_le:
            continue
        ek_1145 = (ed.year, ed.month, ed.day, 11, 45)
        ek_1400 = (ed.year, ed.month, ed.day, 14, 0)
        if ek_1400 < last_x:
            continue
        s2v = r[s2_col]
        d1v = r["dam_chg_1d"]
        xd = r[xd_c]
        xb, xa = r[xb_c], r[xa_c]
        if xd is None or not all(v is not None and np.isfinite(v) for v in (xb, xa)):
            continue
        has_s2 = (ek_1145 >= last_x) and (s2v is not None and np.isfinite(s2v) and abs(s2v) >= s2_thr)
        has_s1 = (d1v is not None and np.isfinite(d1v) and abs(d1v) >= s1_thr)
        if not has_s2 and not has_s1:
            continue

        if has_s2:
            eb, ea = r["b11"], r["a11"]
            if not all(v is not None and np.isfinite(v) for v in (eb, ea)):
                continue
            side = 1 if s2v > 0 else -1
            ep = ea if side > 0 else eb
            if has_s1 and (d1v * side < 0):
                # Flip at 14:00 IST — pay real spread + fees on BOTH legs!
                b14, a14 = r["b14"], r["a14"]
                if not all(v is not None and np.isfinite(v) for v in (b14, a14)):
                    continue
                xp1 = b14 if side > 0 else a14
                f1 = spr.exact_rt_fee_rs(ep if side > 0 else xp1, xp1 if side > 0 else ep)
                n1 = side * (xp1 - ep) * LOT_MWH - f1
                trades.append({"entry_date": ed, "exit_date": ed, "ticker": r["ticker"], "side": side, "entry_px": float(ep), "exit_px": float(xp1), "net_rs": float(n1), "tag": "s2_flipped"})
                # Reverse leg at 14:00
                nside = -side
                ep2 = a14 if nside > 0 else b14
                xp2 = xb if nside > 0 else xa
                f2 = spr.exact_rt_fee_rs(ep2 if nside > 0 else xp2, xp2 if nside > 0 else ep2)
                n2 = nside * (xp2 - ep2) * LOT_MWH - f2
                trades.append({"entry_date": ed, "exit_date": xd, "ticker": r["ticker"], "side": nside, "entry_px": float(ep2), "exit_px": float(xp2), "net_rs": float(n2), "tag": "s1_flip_in"})
                last_x = (xd.year, xd.month, xd.day, 23, 30)
                continue
            xp = xb if side > 0 else xa
            fee = spr.exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep)
            net = side * (xp - ep) * LOT_MWH - fee
            trades.append({"entry_date": ed, "exit_date": xd, "ticker": r["ticker"], "side": side, "entry_px": float(ep), "exit_px": float(xp), "net_rs": float(net), "tag": "s2_hold"})
            last_x = (xd.year, xd.month, xd.day, 23, 30)
        else:
            # Pure S1 at 14:00
            eb, ea = r["b14"], r["a14"]
            if not all(v is not None and np.isfinite(v) for v in (eb, ea)):
                continue
            side = 1 if d1v > 0 else -1
            ep = ea if side > 0 else eb
            xp = xb if side > 0 else xa
            fee = spr.exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep)
            net = side * (xp - ep) * LOT_MWH - fee
            trades.append({"entry_date": ed, "exit_date": xd, "ticker": r["ticker"], "side": side, "entry_px": float(ep), "exit_px": float(xp), "net_rs": float(net), "tag": "s1_only"})
            last_x = (xd.year, xd.month, xd.day, 23, 30)
    return trades


def sim_s3_from_day(dam_d: pl.DataFrame, mcx_d: pl.DataFrame, entry_day: int, window: int = 14) -> dict[dt.date, float]:
    """Run S3 BOM anchor starting at exact entry_day (e.g. D1, D5, D11, D16) incl. live 2026-12."""
    dp, _ = wf3.run_s3_variant(dam_d, mcx_d, {}, entry_day, window, include_live=True)
    return dp


def sim_calendar_switch_1lot(
    s1_mtm: dict[dt.date, float],
    s1_trs: list[dict],
    dam_d: pl.DataFrame,
    mcx_d: pl.DataFrame,
    all_dates: list[dt.date],
    switch_day: int = 10,
) -> tuple[np.ndarray, int]:
    """Strictly 1 lot MAX:
      - Days 1..switch_day: run S1 (or Unified S2v2+S1)
      - Day (switch_day+1)..month-end: close/flatten S1, switch to S3 BOM anchor (fit strictly on MTD+MA14!)
    """
    # Note: trade only S1 entries with entry_date.day <= switch_day - 2 (so exited before switch_day!)
    # and enter S3 at entry_day = switch_day!
    m_s3 = sim_s3_from_day(dam_d, mcx_d, entry_day=switch_day, window=14)
    early_trs = [t for t in s1_trs if t["entry_date"].day <= switch_day - 2]
    cm = {}
    for r in mcx_d.filter(pl.col("contract_rank") == 1).select("ticker", "date", "close").iter_rows(named=True):
        cm[(r["ticker"], r["date"])] = float(r["close"])
    m_early = wf3.trades_to_daily_mtm_any(early_trs, cm, all_dates)
    arr = np.array([m_early.get(d, 0.0) + m_s3.get(d, 0.0) for d in all_dates], dtype=np.float64)
    return arr, len(early_trs) + 17


def sim_s1_close_t2_hold_with_d1_s3_tail(
    mcx_df: pl.DataFrame,
    dam_d: pl.DataFrame,
    mcx_d: pl.DataFrame,
    all_dates: list[dt.date],
    cm_map: dict,
    switch_day: int = 6,
) -> tuple[np.ndarray, int]:
    """Pure 5-day switch!
      - D1..(switch_day-1): run S3 D1/14d (captures the big D1-5 +₹89k anchor jump!) OR S1+S2v2!
      - Actually test BOTH:
        * S3 D1->D5 (exit D5) then S1-t+2 (D6->D25)
        * S1-t+2 (D1->D5) then S3 D6->Expiry
    """
    pass


def report_line(name: str, lots: int, n_tr: int, arr: np.ndarray, all_dates: list[dt.date], r3_wins, d_ym: np.ndarray) -> str:
    is_comp = d_ym <= "2026-11"
    is_l6 = np.array([d >= dt.date(2026, 6, 19) for d in all_dates])
    is_l3 = np.array([d >= dt.date(2026, 9, 18) for d in all_dates])
    comp = float(arr[is_comp].sum())
    tot = float(arr.sum())
    l6 = float(arr[is_l6].sum())
    l3 = float(arr[is_l3].sum())
    sh = wf3.sharpe_daily(arr)
    sh6 = wf3.sharpe_daily(arr[is_l6])
    mdd = wf3.dd_from_daily(arr)
    r3v = [float(arr[(d_ym >= s) & (d_ym <= e)].sum()) for _, s, e in r3_wins]
    pos3 = sum(1 for v in r3v if v > 0)
    worst3 = min(r3v)
    margin = lots * 45000.0
    ann_roc = tot * (252.0 / len(arr)) / margin * 100.0
    return (
        f"| {name:40s} | {lots}L | {n_tr:3d} | {fmt_rs(comp):>10s} | **{fmt_rs(tot):>10s}** | "
        f"{fmt_rs(l6):>9s} ({sh6:+.2f}) | {fmt_rs(l3):>9s} | {sh:+.2f} | {fmt_rs(mdd):>9s} | "
        f"{pos3:2d}/{len(r3v)} | {fmt_rs(worst3):>9s} | {ann_roc:+5.0f}% |"
    )


def main() -> int:
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    mcx_daily = pl.read_parquet(MCX_DAILY)

    # Enrich 11:45 panel with S2v2 (00-09 & 00-11), dam_chg_1d, dte
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    cols_09 = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd"]
    cols_11 = groups["F3+eve_late+t_00_11"]
    p_09, _, _ = st.run_3m_block_wf(df_s2, cols_09, groups["F0_cal"], roll_days=None)
    p_11, _, _ = st.run_3m_block_wf(df_s2, cols_11, groups["F0_cal"], roll_days=None)
    mcx_1145 = st.load_mcx_rank1_1145_panel()
    dam_chg = dam_d.sort("date").with_columns(
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d")
    ).select((pl.col("date") - pl.duration(days=1)).alias("date"), "dam_chg_1d")
    mj = (
        mcx_1145
        .join(dam_chg, on="date", how="left")
        .join(p_09.select("date", pl.col("yhat_blend").alias("s2_09")), on="date", how="inner")
        .join(p_11.select("date", pl.col("yhat_blend").alias("s2_11")), on="date", how="left")
        .with_columns((pl.col("expiry") - pl.col("date")).dt.total_days().alias("dte"))
        .sort("date")
    )

    all_dates_raw = sorted(mj["date"].unique().to_list())
    m_s3_d1 = sim_s3_from_day(dam_d, mcx_daily, 1, 14)
    m_s3_d5 = sim_s3_from_day(dam_d, mcx_daily, 5, 14)
    m_s3_d1_sl, _ = wf3.run_s3_variant(dam_d, mcx_daily, {}, 1, 14, stop_loss_mwh=350.0, include_live=True)

    all_dates = sorted(set(all_dates_raw) | set(m_s3_d5.keys()))
    all_dates = [d for d in all_dates if dt.date(2025, 8, 1) <= d <= dt.date(2026, 12, 18)]
    d_ym = np.array([d.strftime("%Y-%m") for d in all_dates])
    r3_wins = wf3.rolling_3m_windows(sorted(set(d_ym.tolist())))
    cm_map = {(r["ticker"], r["date"]): float(r["close_mid"]) for r in mj.select("ticker", "date", "close_mid").iter_rows(named=True) if r["close_mid"] is not None and np.isfinite(r["close_mid"])}

    def vec_m(m):
        return np.array([m.get(d, 0.0) for d in all_dates], dtype=np.float64)

    def tr_vec(trs):
        return vec_m(wf3.trades_to_daily_mtm_any(trs, cm_map, all_dates))

    # Static 1-lot baselines
    panel = spr.load_full_intraday_panel()
    r1 = spr.enrich_rank1(panel, dam_d).with_columns(
        pl.when(pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= 300.0)).then(pl.col("dam_chg_1d")).otherwise(0.0).alias("_sig")
    )
    tr_s1_t2 = spr.simulate_s1(r1, "_sig", "t1400_b", "t1400_a", "p2_close_b", "p2_close_a", "d_p2", 1400, 2330, "taker")
    tr_s1_t2_nodte = [t for t in tr_s1_t2 if t["dte"] > 3]
    tr_s2_09 = st.sim_s2v2(mj, "s2_09", 350.0, "p1_close", "taker", 0.0)
    tr_s2_11_t2 = st.sim_s2v2(mj, "s2_11", 350.0, "p2_close", "taker", 0.0)

    # UNIFIED 1-LOT S2v2 -> S1 (MAX 1 LOT EVER!)
    tr_uni_p2 = sim_unified_s2_s1_1lot(mj, "s2_09", 350.0, 300.0, "p2_close", skip_dte_le=3)
    tr_uni_p2_all = sim_unified_s2_s1_1lot(mj, "s2_09", 350.0, 300.0, "p2_close", skip_dte_le=-1)
    tr_uni_p1 = sim_unified_s2_s1_1lot(mj, "s2_09", 350.0, 300.0, "p1_close", skip_dte_le=3)
    tr_uni_p2_500 = sim_unified_s2_s1_1lot(mj, "s2_09", 400.0, 300.0, "p2_close", skip_dte_le=3)

    # CALENDAR-SWITCH 1-LOT (Early month Unified S2v2/S1 -> Late month S3!)
    a_sw_6, n_sw_6 = sim_calendar_switch_1lot(wf3.trades_to_daily_mtm_any(tr_uni_p2_all, cm_map, all_dates), tr_uni_p2_all, dam_d, mcx_daily, all_dates, switch_day=6)
    a_sw_10, n_sw_10 = sim_calendar_switch_1lot(wf3.trades_to_daily_mtm_any(tr_uni_p2_all, cm_map, all_dates), tr_uni_p2_all, dam_d, mcx_daily, all_dates, switch_day=10)
    a_sw_15, n_sw_15 = sim_calendar_switch_1lot(wf3.trades_to_daily_mtm_any(tr_uni_p2_all, cm_map, all_dates), tr_uni_p2_all, dam_d, mcx_daily, all_dates, switch_day=15)
    a_sw_s1_10, n_sw_s1_10 = sim_calendar_switch_1lot(wf3.trades_to_daily_mtm_any(tr_s1_t2, cm_map, all_dates), tr_s1_t2, dam_d, mcx_daily, all_dates, switch_day=10)

    # Also test 1-lot STATIC S1-t+2 on D1-15 vs S3 D1-31 vs Unified 1-lot + 1-lot S3 (2L!)
    v_uni = tr_vec(tr_uni_p2)
    v_s1t2 = tr_vec(tr_s1_t2_nodte)
    v_s3d1 = vec_m(m_s3_d1)
    v_s3d5 = vec_m(m_s3_d5)
    v_s3d1sl = vec_m(m_s3_d1_sl)
    v_s2_09 = tr_vec(tr_s2_09)
    v_s2_11_t2 = tr_vec(tr_s2_11_t2)

    print("| Strategy / Switching Rule | Lots | Tr | Comp16 ₹ | **All17 ₹** | Last 6M (Sh) | Last 3M | D-Sh | MaxDD ₹ | Roll3m | Worst 3m | AnnROC* |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows = [
        ("Static S1 DAM≥300 Close(t+2)", 1, len(tr_s1_t2), tr_vec(tr_s1_t2)),
        ("Static S1 DAM≥300 t+2 (skip DTE≤3)", 1, len(tr_s1_t2_nodte), v_s1t2),
        ("Static S2v2 (00-09) P1 Close", 1, len(tr_s2_09), v_s2_09),
        ("Static S3 D1/14d Base (incl. live Dec)", 1, 17, v_s3d1),
        ("Static S3 D1/14d SL ₹350 (incl. Dec)", 1, 17, v_s3d1sl),
        ("Static S3 D5/14d Base (incl. live Dec)", 1, 17, v_s3d5),
        ("**1L Unified S2v2(00-09)→S1 t+2 (all)**", 1, len(tr_uni_p2_all), tr_vec(tr_uni_p2_all)),
        ("**1L Unified S2v2(00-09)→S1 t+2 (DTE>3)**", 1, len(tr_uni_p2), v_uni),
        ("1L Unified S2v2(≥400)→S1 t+2 (DTE>3)", 1, len(tr_uni_p2_500), tr_vec(tr_uni_p2_500)),
        ("1L Unified S2v2(00-09)→S1 t+1 (DTE>3)", 1, len(tr_uni_p1), tr_vec(tr_uni_p1)),
        ("1L Switch: Uni D1–4 → S3 D6–Exp", 1, n_sw_6, a_sw_6),
        ("1L Switch: Uni D1–8 → S3 D10–Exp", 1, n_sw_10, a_sw_10),
        ("1L Switch: Uni D1–13 → S3 D15–Exp", 1, n_sw_15, a_sw_15),
        ("1L Switch: S1-t2 D1–8 → S3 D10–Exp", 1, n_sw_s1_10, a_sw_s1_10),
        ("**2L: 1×Uni(t+2) + 1×S3 D5/14d**", 2, len(tr_uni_p2) + 17, v_uni + v_s3d5),
        ("**2L: 1×Uni(t+2) + 1×S3 D1 SL ₹350**", 2, len(tr_uni_p2) + 17, v_uni + v_s3d1sl),
        ("2L: 1×Uni(t+2) + 1×S3 D1 Base", 2, len(tr_uni_p2) + 17, v_uni + v_s3d1),
        ("2L: 1×S1-t2 + 1×S3 D5 Base", 2, len(tr_s1_t2_nodte) + 17, v_s1t2 + v_s3d5),
        ("3L: S2v2-t2 + S1-t2 + S3 D5", 3, len(tr_s2_11_t2) + len(tr_s1_t2) + 17, v_s2_11_t2 + tr_vec(tr_s1_t2) + v_s3d5),
    ]
    for name, lt, nt, arr in rows:
        print(report_line(name, lt, nt, arr, all_dates, r3_wins, d_ym))

    print("\nUnified 1-Lot S2v2->S1 t+2 (DTE>3) leg breakdown:")
    for tag in ("s2_hold", "s1_only", "s2_flipped", "s1_flip_in"):
        sub = [t["net_rs"] for t in tr_uni_p2 if t["tag"] == tag]
        if sub:
            print(f"  {tag:12s}: n={len(sub):2d} | tot={sum(sub):+10,.0f} | avg={np.mean(sub):+8,.0f} | WR={np.mean(np.array(sub)>0)*100:4.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
