#!/usr/bin/env python3
"""Strategy 3 — Beginning-of-Month Regime Anchoring: True Daily-MTM Backtest & Tearsheet.

STRICT RULES:
- Uses Polars + NumPy + JAX ONLY (no pandas).
- Strictly 1 lot (50 MWh) on MCX ELECDMBL Rank 1 inside its delivery month.
- Completed months: 2025-08 -> 2026-11 (n = 16). Live 2026-12 tracked separately.
- Exact verified MCXCCL DDR settlement formula:
    DDR = round(sum(DailyAvgMCP_d * DailyMCV_d) / sum(DailyMCV_d))
- Strictly causal signal:
    * On trading date t close (~23:30 IST), IEX DAM through min(t + 1d, month_end) is cleared.
    * DOW multipliers (centered 7d ratio for MCP & MCV, normalized to mean 1.0) fit ONLY on prior months < ym.
    * Anchor = trailing W-day mean MCP & MCV strictly <= known_end.
- Realistic costs:
    * Entry: 0.5 * entry_day_median_spread (plus sensitivity to month median spread & expiry-day close exit).
    * Fees: exact MCX RT statutory + brokerage fee at actual fill prices (₹20/order brok,
      ₹2.10/lakh MCX, ₹10/cr SEBI, 18% GST on brok+MCX+SEBI, 0.01% CTT sell, 0.002% stamp buy).
    * Cash-settled expiry exit spread = 0 (expiry-day close exit sensitivity explicitly reported).

Outputs:
- reports/strategy3_tearsheet.html (self-contained dark-mode interactive HTML, inline SVG + JS, zero CDN)
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
OUT_HTML = ROOT / "reports" / "strategy3_tearsheet.html"

LOT_MWH = 50.0
COMP_START_YM = "2025-08"
COMP_END_YM = "2026-11"
LIVE_YM = "2026-12"


def exact_leg_fees_rs(entry_px: float, exit_px: float, side: int) -> tuple[float, float]:
    """Split exact MCX RT fee into entry leg and exit leg (sums identically to exact RT fee)."""
    buy_n = (entry_px if side > 0 else exit_px) * LOT_MWH
    sell_n = (exit_px if side > 0 else entry_px) * LOT_MWH

    entry_n = entry_px * LOT_MWH
    exit_n = exit_px * LOT_MWH

    e_brok = 20.0
    x_brok = 20.0
    e_mcx = entry_n * 2.10e-5
    x_mcx = exit_n * 2.10e-5
    e_sebi = entry_n * 1.0e-6
    x_sebi = exit_n * 1.0e-6
    e_gst = 0.18 * (e_brok + e_mcx + e_sebi)
    x_gst = 0.18 * (x_brok + x_mcx + x_sebi)

    # Stamp duty on buy leg, CTT on sell leg
    e_tax = entry_n * 2.0e-5 if side > 0 else entry_n * 1.0e-4
    x_tax = exit_n * 1.0e-4 if side > 0 else exit_n * 2.0e-5

    entry_fee = e_brok + e_mcx + e_sebi + e_gst + e_tax
    exit_fee = x_brok + x_mcx + x_sebi + x_gst + x_tax
    # Sanity check against combined formula
    tot = 40.0 + (buy_n + sell_n) * (2.10e-5 + 1.0e-6)
    tot = tot + 0.18 * tot + sell_n * 1.0e-4 + buy_n * 2.0e-5
    assert abs((entry_fee + exit_fee) - tot) < 1e-6
    return entry_fee, exit_fee


def load_data() -> tuple[pl.DataFrame, dict[dt.date, dict], dict[str, int], dict[str, float], dict[str, pl.DataFrame]]:
    dam = (
        pl.read_parquet(IEX_DAILY)
        .sort("date")
        .with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym"),
            (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
            pl.col("date").dt.weekday().alias("dow"),  # Mon=1..Sun=7
        )
    )
    dam_map = {r["date"]: r for r in dam.iter_rows(named=True)}

    final_ddr_rows = dam.group_by("ym").agg(
        (pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("raw_ddr"),
        pl.col("date").count().alias("n_obs"),
    )
    final_ddr: dict[str, int] = {}
    final_ddr_raw: dict[str, float] = {}
    for r in final_ddr_rows.iter_rows(named=True):
        final_ddr_raw[r["ym"]] = float(r["raw_ddr"])
        final_ddr[r["ym"]] = int(round(float(r["raw_ddr"])))

    mcx = (
        pl.read_parquet(MCX_DAILY)
        .filter(pl.col("contract_rank") == 1)
        .with_columns(pl.col("expiry").dt.strftime("%Y-%m").alias("ym"))
        .filter(
            (pl.col("ym") >= COMP_START_YM)
            & (pl.col("ym") <= LIVE_YM)
            & (pl.col("date").dt.strftime("%Y-%m") == pl.col("ym"))
        )
        .sort("date")
    )
    mcx_by_ym = {
        ym: mcx.filter(pl.col("ym") == ym).sort("date")
        for ym in sorted(mcx["ym"].unique().to_list())
    }
    return dam, dam_map, final_ddr, final_ddr_raw, mcx_by_ym


def build_causal_dow_cache(dam: pl.DataFrame, yms: list[str]) -> dict[str, dict[int, tuple[float, float]]]:
    """Causal DOW multipliers for MCP and MCV using strictly prior months < ym.

    Uses centered 7-day rolling average on dates strictly in months < ym,
    then normalizes both multiplier sets so mean across Mon..Sun == 1.0.
    """
    cache: dict[str, dict[int, tuple[float, float]]] = {}
    for ym in yms:
        sub = (
            dam.filter(pl.col("ym") < ym)
            .sort("date")
            .with_columns(
                pl.col("mcp_rs_mwh").rolling_mean(window_size=7, center=True).alias("ma7"),
                pl.col("mcv_mwh").rolling_mean(window_size=7, center=True).alias("vma7"),
            )
            .filter(pl.col("ma7").is_finite() & pl.col("vma7").is_finite() & (pl.col("ma7") > 0))
            .group_by("dow")
            .agg(
                (pl.col("mcp_rs_mwh") / pl.col("ma7")).mean().alias("rm"),
                (pl.col("mcv_mwh") / pl.col("vma7")).mean().alias("rv"),
            )
        )
        raw = {int(r["dow"]): (float(r["rm"]), float(r["rv"])) for r in sub.iter_rows(named=True)}
        m_avg = float(np.mean([v[0] for v in raw.values()]))
        v_avg = float(np.mean([v[1] for v in raw.values()]))
        cache[ym] = {k: (v[0] / m_avg, v[1] / v_avg) for k, v in raw.items()}
    return cache


def compute_fair_ddr(
    td: dt.date,
    ym: str,
    window: int,
    dam_map: dict[dt.date, dict],
    dow_mult: dict[int, tuple[float, float]],
    use_d1_dam: bool = True,
    use_dow: bool = True,
) -> dict:
    month_end = (td.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
    known_end = min(td + dt.timedelta(days=1), month_end) if use_d1_dam else td
    rem_days = (month_end - known_end).days

    # Realized exact MTD through known_end
    r_num = 0.0
    r_mcv = 0.0
    c = td.replace(day=1)
    while c <= known_end:
        dr = dam_map[c]
        r_num += float(dr["mcp_rs_mwh"]) * float(dr["mcv_mwh"])
        r_mcv += float(dr["mcv_mwh"])
        c += dt.timedelta(days=1)
    mtd_ddr = r_num / r_mcv

    # Trailing W-day anchor strictly <= known_end
    anch_dates = [known_end - dt.timedelta(days=k) for k in range(window)]
    mcp_anchor = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in anch_dates]))
    mcv_anchor = float(np.mean([dam_map[d]["mcv_mwh"] for d in anch_dates]))

    p_num = r_num
    p_mcv = r_mcv
    dc = known_end + dt.timedelta(days=1)
    while dc <= month_end:
        if use_dow:
            rm_d, rv_d = dow_mult[dc.isoweekday()]
        else:
            rm_d, rv_d = 1.0, 1.0
        pm = mcp_anchor * rm_d
        pv = mcv_anchor * rv_d
        p_num += pm * pv
        p_mcv += pv
        dc += dt.timedelta(days=1)

    return {
        "known_end": known_end,
        "month_end": month_end,
        "rem_days": rem_days,
        "mtd_days": (known_end - td.replace(day=1)).days + 1,
        "mtd_ddr": mtd_ddr,
        "mcp_anchor": mcp_anchor,
        "mcv_anchor": mcv_anchor,
        "fair_ddr": p_num / p_mcv,
    }


def jax_bootstrap_monthly(monthly_pnls: np.ndarray, n_boot: int = 20000, seed: int = 42) -> dict:
    """Vectorized JAX bootstrap of monthly Sharpe & mean PnL for honest n=16 uncertainty."""
    x = jnp.asarray(monthly_pnls, dtype=jnp.float64)
    n = x.shape[0]
    key = jax.random.PRNGKey(seed)
    idx = jax.random.randint(key, shape=(n_boot, n), minval=0, maxval=n)
    samp = x[idx]
    mu = jnp.mean(samp, axis=1)
    sd = jnp.std(samp, axis=1, ddof=1)
    sh = jnp.where(sd > 1e-9, mu / sd * jnp.sqrt(12.0), 0.0)
    sh_lo, sh_med, sh_hi = np.percentile(np.asarray(sh), [2.5, 50.0, 97.5])
    mu_lo, mu_hi = np.percentile(np.asarray(mu), [2.5, 97.5])
    prob_pos = float(np.mean(np.asarray(mu) > 0.0) * 100.0)
    return {
        "sh_ci_lo": round(float(sh_lo), 2),
        "sh_ci_hi": round(float(sh_hi), 2),
        "sh_boot_med": round(float(sh_med), 2),
        "mo_mean_ci_lo": round(float(mu_lo), 0),
        "mo_mean_ci_hi": round(float(mu_hi), 0),
        "prob_pos_pct": round(prob_pos, 1),
    }


def run_daily_mtm_backtest(
    comp_yms: list[str],
    mcx_by_ym: dict[str, pl.DataFrame],
    dam_map: dict[dt.date, dict],
    final_ddr: dict[str, int],
    dow_cache: dict[str, dict[int, tuple[float, float]]],
    entry_day: int,
    window: int,
    threshold: float = 0.0,
    use_d1_dam: bool = True,
    use_dow: bool = True,
    spread_mode: str = "entry_day",  # "entry_day" | "month_median" | "zero"
    exit_mode: str = "ddr",  # "ddr" | "expiry_close"
) -> dict:
    """True daily MTM backtest on 1 lot (50 MWh) across all 16 completed months."""
    daily_series: list[dict] = []
    trades: list[dict] = []
    monthly: list[dict] = []

    cum_eq = 0.0
    peak_eq = 0.0

    for ym in comp_yms:
        mdf = mcx_by_ym[ym].sort("date")
        rows = list(mdf.iter_rows(named=True))
        mo_med_sprd = float(mdf["spread_rs_med"].median())
        exp_row = rows[-1]
        ddr = float(final_ddr[ym])
        exit_px = ddr if exit_mode == "ddr" else float(exp_row["close"])

        # Find first MCX trading day >= entry_day inside month
        entry_idx = None
        for i, r in enumerate(rows):
            if r["date"].day >= entry_day:
                entry_idx = i
                break

        if entry_idx is None:
            # No qualifying trading day (e.g., safety)
            for r in rows:
                daily_series.append(
                    {
                        "date": r["date"].isoformat(),
                        "ym": ym,
                        "ticker": r["ticker"],
                        "mark": float(r["close"]),
                        "side": 0,
                        "event": "FLAT",
                        "daily_rs": 0.0,
                        "cum_rs": round(cum_eq, 2),
                        "dd_rs": round(cum_eq - peak_eq, 2),
                    }
                )
            monthly.append({"ym": ym, "pnl_rs": 0.0, "traded": False, "side": "FLAT"})
            continue

        er = rows[entry_idx]
        td = er["date"]
        proj = compute_fair_ddr(
            td, ym, window, dam_map, dow_cache[ym], use_d1_dam=use_d1_dam, use_dow=use_dow
        )
        edge = proj["fair_ddr"] - float(er["close"])

        if abs(edge) < threshold or abs(edge) < 1e-12:
            for r in rows:
                daily_series.append(
                    {
                        "date": r["date"].isoformat(),
                        "ym": ym,
                        "ticker": r["ticker"],
                        "mark": float(r["close"]),
                        "side": 0,
                        "event": "FLAT",
                        "daily_rs": 0.0,
                        "cum_rs": round(cum_eq, 2),
                        "dd_rs": round(cum_eq - peak_eq, 2),
                    }
                )
            monthly.append({"ym": ym, "pnl_rs": 0.0, "traded": False, "side": "FLAT"})
            continue

        side = 1 if edge > 0 else -1
        if spread_mode == "entry_day":
            e_sprd = float(er["spread_rs_med"])
        elif spread_mode == "month_median":
            e_sprd = mo_med_sprd
        else:
            e_sprd = 0.0
        x_sprd = 0.0 if exit_mode == "ddr" else float(exp_row["spread_rs_med"])

        entry_fill = float(er["close"]) + side * 0.5 * e_sprd
        exit_fill = exit_px - side * 0.5 * x_sprd
        entry_fee, exit_fee = exact_leg_fees_rs(entry_fill, exit_fill, side)

        # Track intra-month daily MTM
        mo_start_eq = cum_eq
        mo_trade_eq = 0.0
        mo_peak_intra = 0.0
        mo_min_intra = 0.0
        mo_max_dd_intra = 0.0
        prev_mark = None

        for i, r in enumerate(rows):
            d_iso = r["date"].isoformat()
            close_px = float(r["close"])
            if i < entry_idx:
                d_pnl = 0.0
                ev = "FLAT"
                s_act = 0
            elif i == entry_idx:
                # Immediate entry cost: half-spread + entry-leg fee vs entry close mark
                d_pnl = side * (close_px - entry_fill) * LOT_MWH - entry_fee
                ev = "ENTRY"
                s_act = side
                prev_mark = close_px
            else:
                d_pnl = side * (close_px - prev_mark) * LOT_MWH
                ev = "EXP_CLOSE" if i == len(rows) - 1 else "HOLD"
                s_act = side
                prev_mark = close_px

            cum_eq += d_pnl
            mo_trade_eq += d_pnl
            peak_eq = max(peak_eq, cum_eq)
            if i >= entry_idx:
                mo_peak_intra = max(mo_peak_intra, mo_trade_eq)
                mo_min_intra = min(mo_min_intra, mo_trade_eq)
                mo_max_dd_intra = min(mo_max_dd_intra, mo_trade_eq - mo_peak_intra)

            daily_series.append(
                {
                    "date": d_iso,
                    "ym": ym,
                    "ticker": r["ticker"],
                    "mark": round(close_px, 2),
                    "side": s_act,
                    "event": ev,
                    "daily_rs": round(d_pnl, 2),
                    "cum_rs": round(cum_eq, 2),
                    "dd_rs": round(cum_eq - peak_eq, 2),
                }
            )

        # Settlement leg (cash-settled to exact DDR; or exit spread + exit fee if expiry close)
        settle_pnl = side * (exit_fill - prev_mark) * LOT_MWH - exit_fee
        cum_eq += settle_pnl
        mo_trade_eq += settle_pnl
        peak_eq = max(peak_eq, cum_eq)
        mo_peak_intra = max(mo_peak_intra, mo_trade_eq)
        mo_min_intra = min(mo_min_intra, mo_trade_eq)
        mo_max_dd_intra = min(mo_max_dd_intra, mo_trade_eq - mo_peak_intra)

        settle_label = f"{exp_row['date'].isoformat()}*" if exit_mode == "ddr" else exp_row["date"].isoformat()
        if exit_mode == "ddr":
            # Append cash-settlement event on month-end (or expiry date labeled clearly)
            daily_series.append(
                {
                    "date": proj["month_end"].isoformat(),
                    "ym": ym,
                    "ticker": exp_row["ticker"],
                    "mark": round(exit_fill, 2),
                    "side": 0,
                    "event": "SETTLE",
                    "daily_rs": round(settle_pnl, 2),
                    "cum_rs": round(cum_eq, 2),
                    "dd_rs": round(cum_eq - peak_eq, 2),
                }
            )
        else:
            # Fold expiry exit fee + half-spread directly into the expiry day row
            daily_series[-1]["daily_rs"] = round(daily_series[-1]["daily_rs"] + settle_pnl, 2)
            daily_series[-1]["cum_rs"] = round(cum_eq, 2)
            daily_series[-1]["dd_rs"] = round(cum_eq - peak_eq, 2)
            daily_series[-1]["event"] = "EXP_EXIT"

        gross_rs = side * (exit_px - float(er["close"])) * LOT_MWH
        spread_rs = 0.5 * (e_sprd + x_sprd) * LOT_MWH
        fee_rs = entry_fee + exit_fee
        net_rs = gross_rs - spread_rs - fee_rs
        assert abs(net_rs - mo_trade_eq) < 1e-4, f"MTM mismatch in {ym}: {net_rs} vs {mo_trade_eq}"
        assert abs((cum_eq - mo_start_eq) - net_rs) < 1e-4

        trades.append(
            {
                "ym": ym,
                "entry_date": td.isoformat(),
                "expiry_date": exp_row["date"].isoformat(),
                "settle_date": proj["month_end"].isoformat() if exit_mode == "ddr" else settle_label,
                "ticker": er["ticker"],
                "side": "LONG" if side > 0 else "SHORT",
                "mcx_close": round(float(er["close"]), 1),
                "fair_ddr": round(proj["fair_ddr"], 1),
                "mtd_ddr": round(proj["mtd_ddr"], 1),
                "anchor_mcp": round(proj["mcp_anchor"], 1),
                "edge": round(edge, 1),
                "rem_days": proj["rem_days"],
                "entry_fill": round(entry_fill, 2),
                "exit_px": round(exit_fill, 2),
                "ddr": int(final_ddr[ym]),
                "exp_close": round(float(exp_row["close"]), 1),
                "basis_exp_ddr": round(float(exp_row["close"]) - final_ddr[ym], 1),
                "entry_sprd": round(e_sprd, 1),
                "spread_rs": round(spread_rs, 2),
                "fee_rs": round(fee_rs, 2),
                "gross_rs": round(gross_rs, 2),
                "net_rs": round(net_rs, 2),
                "intra_peak_rs": round(mo_peak_intra, 0),
                "intra_trough_rs": round(mo_min_intra, 0),
                "intra_dd_rs": round(mo_max_dd_intra, 0),
                "cum_rs": round(cum_eq, 2),
                "n_hold_days": len(rows) - entry_idx,
            }
        )
        monthly.append({"ym": ym, "pnl_rs": round(net_rs, 2), "traded": True, "side": "LONG" if side > 0 else "SHORT"})

    # Compute exact Daily-MTM risk metrics over market trading days (exclude FLAT wait-before-entry rows?
    # Keep ALL MCX trading days across the 16 months so annualized Sharpe is strictly calendar-consistent!)
    trading_daily = [r for r in daily_series if r["event"] != "SETTLE"]
    # For settlement days, fold SETTLE pnl into that month's expiry day for pure trading-day return series?
    # Wait: keep SETTLE as its own cash-settlement bar on the curve, AND compute Daily-MTM Sharpe on
    # ALL trading days + settlement mark (or strictly all equity steps). Let's check both!
    eq_arr = np.array([r["cum_rs"] for r in daily_series], dtype=np.float64)
    dd_arr = np.array([r["dd_rs"] for r in daily_series], dtype=np.float64)
    d_pnl_arr = np.array([r["daily_rs"] for r in daily_series], dtype=np.float64)
    # Also compute pure active-trading-day series (only days in position + settle)
    active_pnl = np.array([r["daily_rs"] for r in daily_series if r["side"] != 0 or r["event"] == "SETTLE"], dtype=np.float64)

    # Pure MCX trading-day series (fold settle into next day? Better: count exact span years)
    d0 = dt.date.fromisoformat(daily_series[0]["date"])
    d1 = dt.date.fromisoformat(daily_series[-1]["date"])
    span_yrs = (d1 - d0).days / 365.25
    total_net = float(eq_arr[-1])
    ann_pnl = total_net / span_yrs

    # Max DD location (peak -> trough)
    dd_idx = int(np.argmin(dd_arr))
    max_dd = float(dd_arr[dd_idx])
    dd_trough_date = daily_series[dd_idx]["date"]
    peak_val = float(eq_arr[dd_idx] - max_dd)
    peak_idx = 0
    for k in range(dd_idx, -1, -1):
        if abs(eq_arr[k] - peak_val) < 1e-4 or (peak_val == 0.0 and k == 0):
            peak_idx = k
            break
    dd_peak_date = "Start" if peak_val == 0.0 and dd_idx > 0 and eq_arr[0] < 0 else daily_series[peak_idx]["date"]
    if peak_val == 0.0 and eq_arr[peak_idx] < 0:
        dd_peak_date = "Start (₹0)"

    # Daily-MTM Sharpe & Sortino (annualized by 252 trading days over ALL equity observations)
    # Note: trading_daily count ≈ 333 over 1.33 yrs ≈ 250/yr, matching 252 closely.
    d_mean = float(d_pnl_arr.mean())
    d_std = float(d_pnl_arr.std(ddof=1)) if len(d_pnl_arr) > 1 else 0.0
    daily_sharpe = d_mean / (d_std + 1e-9) * np.sqrt(252.0)

    # Downside deviation relative to 0 (RMS of negative daily PnLs over full sample)
    down_sq = np.minimum(d_pnl_arr, 0.0) ** 2
    down_dev = float(np.sqrt(np.mean(down_sq)))
    daily_sortino = d_mean / (down_dev + 1e-9) * np.sqrt(252.0)

    # Active-days-only Sharpe (conditional on holding risk)
    a_sharpe = (
        float(active_pnl.mean() / (active_pnl.std(ddof=1) + 1e-9) * np.sqrt(252.0))
        if len(active_pnl) > 2
        else 0.0
    )

    worst_idx = int(np.argmin(d_pnl_arr))
    best_idx = int(np.argmax(d_pnl_arr))

    # Monthly stats (across all 16 months, including flat months if threshold skips!)
    mo_arr = np.array([m["pnl_rs"] for m in monthly], dtype=np.float64)
    mo_sharpe = float(mo_arr.mean() / (mo_arr.std(ddof=1) + 1e-9) * np.sqrt(12.0)) if len(mo_arr) > 2 else 0.0
    mo_down = float(np.sqrt(np.mean(np.minimum(mo_arr, 0.0) ** 2)))
    mo_sortino = float(mo_arr.mean() / (mo_down + 1e-9) * np.sqrt(12.0)) if mo_down > 1e-9 else 99.0

    # Trade stats
    t_arr = np.array([t["net_rs"] for t in trades], dtype=np.float64)
    if len(t_arr) > 0:
        wins = t_arr[t_arr > 0]
        losses = t_arr[t_arr <= 0]
        wr = float(len(wins) / len(t_arr) * 100.0)
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-9 else 99.9
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(losses.mean()) if len(losses) else 0.0
        avg_margin = 0.20 * float(np.mean([t["mcx_close"] * LOT_MWH for t in trades]))
        t_stat = float(t_arr.mean() / (t_arr.std(ddof=1) / np.sqrt(len(t_arr)) + 1e-9)) if len(t_arr) > 2 else 0.0
        ex_sep = float(sum(t["net_rs"] for t in trades if t["ym"] != "2026-09"))
        sep_share = (total_net - ex_sep) / total_net * 100.0 if abs(total_net) > 1e-9 else 0.0
    else:
        wr = pf = avg_win = avg_loss = t_stat = ex_sep = sep_share = 0.0
        avg_margin = 45000.0

    boot = jax_bootstrap_monthly(mo_arr)
    calmar = ann_pnl / abs(max_dd) if abs(max_dd) > 1e-9 else 99.9

    return {
        "params": {
            "entry_day": entry_day,
            "window": window,
            "threshold": threshold,
            "use_d1_dam": use_d1_dam,
            "use_dow": use_dow,
            "spread_mode": spread_mode,
            "exit_mode": exit_mode,
        },
        "daily": daily_series,
        "trades": trades,
        "monthly": monthly,
        "stats": {
            "n_months": len(comp_yms),
            "n_trades": len(trades),
            "n_daily_obs": len(daily_series),
            "n_active_obs": len(active_pnl),
            "total_net_rs": round(total_net, 0),
            "total_gross_rs": round(float(sum(t["gross_rs"] for t in trades)), 0),
            "total_spread_rs": round(float(sum(t["spread_rs"] for t in trades)), 0),
            "total_fees_rs": round(float(sum(t["fee_rs"] for t in trades)), 0),
            "avg_trade_rs": round(float(t_arr.mean()), 0) if len(t_arr) else 0,
            "avg_trade_mwh": round(float(t_arr.mean() / LOT_MWH), 1) if len(t_arr) else 0.0,
            "ex_sep26_rs": round(ex_sep, 0),
            "sep26_share_pct": round(sep_share, 1),
            "win_rate_pct": round(wr, 1),
            "profit_factor": round(pf, 2),
            "avg_win_rs": round(avg_win, 0),
            "avg_loss_rs": round(avg_loss, 0),
            "max_dd_rs": round(max_dd, 0),
            "max_dd_mwh": round(max_dd / LOT_MWH, 1),
            "dd_peak_date": dd_peak_date,
            "dd_trough_date": dd_trough_date,
            "daily_sharpe": round(daily_sharpe, 2),
            "active_sharpe": round(a_sharpe, 2),
            "daily_sortino": round(daily_sortino, 2),
            "monthly_sharpe": round(mo_sharpe, 2),
            "monthly_sortino": round(mo_sortino, 2),
            "calmar": round(calmar, 2),
            "t_stat": round(t_stat, 2),
            "worst_day_rs": round(float(d_pnl_arr[worst_idx]), 0),
            "worst_day_date": daily_series[worst_idx]["date"],
            "worst_day_ym": daily_series[worst_idx]["ym"],
            "best_day_rs": round(float(d_pnl_arr[best_idx]), 0),
            "best_day_date": daily_series[best_idx]["date"],
            "best_day_ym": daily_series[best_idx]["ym"],
            "avg_margin_rs": round(avg_margin, 0),
            "ann_pnl_rs": round(ann_pnl, 0),
            "ann_roc_pct": round(ann_pnl / avg_margin * 100.0, 1),
            "span_yrs": round(span_yrs, 2),
            "boot": boot,
        },
    }


def compute_live_dec2026(
    mcx_by_ym: dict[str, pl.DataFrame],
    dam_map: dict[dt.date, dict],
    dow_cache: dict[str, dict[int, tuple[float, float]]],
) -> dict:
    mdf = mcx_by_ym[LIVE_YM].sort("date")
    rows = list(mdf.iter_rows(named=True))
    last = rows[-1]
    last_mcx_date = last["date"]
    last_mcx_close = float(last["close"])

    # Exact MTD DDR through latest available DAM date in Dec 2026
    dec_dam_dates = sorted(d for d in dam_map if d.year == 2026 and d.month == 12)
    mtd_num = sum(dam_map[d]["mcp_rs_mwh"] * dam_map[d]["mcv_mwh"] for d in dec_dam_dates)
    mtd_mcv = sum(dam_map[d]["mcv_mwh"] for d in dec_dam_dates)
    mtd_simple = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in dec_dam_dates]))
    mtd_ddr_exact = mtd_num / mtd_mcv
    last_dam_date = dec_dam_dates[-1]

    # Latest fair DDR projection as of 2026-12-18 MCX close (using DAM through Dec 19, and also through Dec 20)
    latest_proj_14 = compute_fair_ddr(last_mcx_date, LIVE_YM, 14, dam_map, dow_cache[LIVE_YM])
    latest_proj_21 = compute_fair_ddr(last_mcx_date, LIVE_YM, 21, dam_map, dow_cache[LIVE_YM])

    positions = []
    for label, eday, win in [
        ("D1 / 14d (2026-12-01)", 1, 14),
        ("D1 / 21d (2026-12-01)", 1, 21),
        ("D3 / 14d (2026-12-03)", 3, 14),
        ("D5 / 14d (first biz >=5)", 5, 14),
        ("D5 / 21d (first biz >=5)", 5, 21),
    ]:
        er = next(r for r in rows if r["date"].day >= eday)
        td = er["date"]
        proj = compute_fair_ddr(td, LIVE_YM, win, dam_map, dow_cache[LIVE_YM])
        edge = proj["fair_ddr"] - float(er["close"])
        side = 1 if edge > 0 else -1
        e_sprd = float(er["spread_rs_med"])
        entry_fill = float(er["close"]) + side * 0.5 * e_sprd
        entry_fee, _ = exact_leg_fees_rs(entry_fill, last_mcx_close, side)
        # Current open MTM marked at 2026-12-18 close (net of entry half-spread + entry fee)
        mtm_rs = side * (last_mcx_close - entry_fill) * LOT_MWH - entry_fee
        # Daily path since entry
        path = []
        eq = 0.0
        prev = None
        for r in rows:
            if r["date"] < td:
                continue
            c = float(r["close"])
            if r["date"] == td:
                d_p = side * (c - entry_fill) * LOT_MWH - entry_fee
            else:
                d_p = side * (c - prev) * LOT_MWH
            prev = c
            eq += d_p
            path.append({"date": r["date"].isoformat(), "close": c, "mtm_rs": round(eq, 0)})
        positions.append(
            {
                "label": label,
                "entry_day": eday,
                "window": win,
                "entry_date": td.isoformat(),
                "mcx_close": round(float(er["close"]), 1),
                "entry_sprd": round(e_sprd, 1),
                "entry_fill": round(entry_fill, 2),
                "mtd_ddr_at_entry": round(proj["mtd_ddr"], 1),
                "anchor_mcp": round(proj["mcp_anchor"], 1),
                "fair_ddr": round(proj["fair_ddr"], 1),
                "edge": round(edge, 1),
                "side": "LONG" if side > 0 else "SHORT",
                "last_close": round(last_mcx_close, 1),
                "entry_fee_rs": round(entry_fee, 2),
                "mtm_rs": round(mtm_rs, 0),
                "mtm_mwh": round(mtm_rs / LOT_MWH, 1),
                "path": path,
            }
        )

    return {
        "ticker": last["ticker"],
        "last_mcx_date": last_mcx_date.isoformat(),
        "last_mcx_close": round(last_mcx_close, 1),
        "last_mcx_sprd": round(float(last["spread_rs_med"]), 1),
        "last_dam_date": last_dam_date.isoformat(),
        "n_dam_days": len(dec_dam_dates),
        "mtd_ddr_exact": round(mtd_ddr_exact, 1),
        "mtd_simple_mean": round(mtd_simple, 1),
        "mtd_cov_bias": round(mtd_ddr_exact - mtd_simple, 1),
        "latest_fair_14": round(latest_proj_14["fair_ddr"], 1),
        "latest_fair_21": round(latest_proj_21["fair_ddr"], 1),
        "positions": positions,
    }


def render_html(payload: dict) -> str:
    data_json = json.dumps(payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MCX ELECDMBL — Strategy 3 (BOM Regime Anchoring) Daily-MTM Tearsheet</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --panel2: #12171e;
    --border: #262c36;
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #3fb950;
    --red: #f85149;
    --blue: #58a6ff;
    --amber: #d29922;
    --purple: #bc8cff;
    --cyan: #39c5cf;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 28px 64px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    line-height: 1.45;
  }}
  h1 {{ font-size: 22px; margin: 0 0 4px; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 11px;
    font-weight: 600; background: #1f2a38; color: var(--blue); border: 1px solid #2d4059;
    vertical-align: middle; margin-left: 6px;
  }}
  .badge.live {{ background: #2d2209; color: var(--amber); border-color: #5c4410; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab {{
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
    padding: 8px 13px; border-radius: 8px; cursor: pointer; font-size: 12.5px; font-weight: 500;
    transition: all .15s;
  }}
  .tab:hover {{ border-color: var(--blue); color: var(--text); }}
  .tab.active {{ background: #1f2a38; border-color: var(--blue); color: var(--text); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 13px;
  }}
  .kpi .lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 19px; font-weight: 600; margin-top: 3px; font-variant-numeric: tabular-nums; }}
  .kpi .hint {{ font-size: 10.5px; color: var(--muted); margin-top: 2px; }}
  .pos {{ color: var(--green); }}
  .neg {{ color: var(--red); }}
  .warn {{ color: var(--amber); }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 16px; position: relative;
  }}
  .card h2 {{
    font-size: 14px; margin: 0 0 10px; font-weight: 600;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; margin-bottom: 16px; }}
  @media (max-width: 980px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .grid-2 .card {{ margin-bottom: 0; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--muted); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot {{ width: 10px; height: 3px; border-radius: 2px; display: inline-block; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .tooltip {{
    position: fixed; pointer-events: none; background: #0d1117f2; border: 1px solid var(--border);
    padding: 8px 10px; border-radius: 6px; font-size: 11.5px; color: var(--text);
    box-shadow: 0 8px 24px #000a; display: none; z-index: 30; font-variant-numeric: tabular-nums;
    max-width: 280px;
  }}
  .table-wrap {{ max-height: 430px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; font-variant-numeric: tabular-nums; }}
  thead th {{
    position: sticky; top: 0; background: #1c222b; color: var(--muted); font-weight: 600;
    text-align: right; padding: 7px 9px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }}
  thead th.l, tbody td.l {{ text-align: left; }}
  tbody td {{ padding: 6px 9px; border-bottom: 1px solid #1e242c; text-align: right; white-space: nowrap; }}
  tbody tr:hover {{ background: #1c232d; }}
  tbody tr.live-row {{ background: #1b170b; }}
  .cell-pos {{ background: rgba(63, 185, 80, 0.14); color: #7ee787; font-weight: 600; }}
  .cell-pos-hi {{ background: rgba(63, 185, 80, 0.28); color: #a5f3ac; font-weight: 700; }}
  .cell-neg {{ background: rgba(248, 81, 73, 0.16); color: #ffa198; }}
  .cell-neu {{ color: var(--muted); }}
  .note {{
    font-size: 11.5px; color: var(--muted); background: var(--panel2); border-left: 3px solid var(--amber);
    padding: 10px 14px; border-radius: 4px; margin-top: 12px;
  }}
  .live-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 12px;
  }}
  .mini-stat {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px;
  }}
  .mini-stat .k {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .mini-stat .v {{ font-size: 16px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
  <h1>
    MCX <code>ELECDMBL</code> — Strategy 3: Beginning-of-Month Regime Anchoring
    <span class="badge">True Daily-MTM · n = 16 Completed Months</span>
  </h1>
  <div class="sub">
    Strictly <strong>1 lot (50 MWh)</strong>, Rank 1 inside delivery month (<code>2025-08</code> → <code>2026-11</code>) ·
    Cash-settled to exact verified MCXCCL DDR (<code>round(Σ MCP·MCV / Σ MCV)</code>) ·
    Causal trailing DAM + prior-months DOW adjustment · Entry cost = <code>0.5 × median_spread</code> + exact MCX RT fees ·
    Live <code>2026-12</code> shown separately.
  </div>

  <div class="controls" id="tabs"></div>
  <div class="kpi-grid" id="kpis"></div>

  <div class="card">
    <h2>
      <span>Cumulative Daily-MTM PnL (₹, 1 Lot = 50 MWh) — Day 1 / Day 3 / Day 5 · 14d vs 21d Anchor</span>
      <span class="legend" id="cum-legend"></span>
    </h2>
    <svg id="chart-cum" viewBox="0 0 1000 330"></svg>
  </div>

  <div class="card">
    <h2>
      <span id="dd-title">Daily-MTM Underwater / Drawdown Curve (₹)</span>
      <span class="legend" id="dd-legend"></span>
    </h2>
    <svg id="chart-dd" viewBox="0 0 1000 225"></svg>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>
        <span id="mo-title">Monthly Net PnL (₹) — 16 Completed + Live Dec '26 MTM</span>
      </h2>
      <svg id="chart-mo" viewBox="0 0 600 245"></svg>
    </div>
    <div class="card">
      <h2>
        <span>Entry-Day Decay (Control Check) — Total Net PnL (₹)</span>
        <span class="legend">
          <span><span class="dot" style="background:#3fb950"></span>14d anchor</span>
          <span><span class="dot" style="background:#58a6ff"></span>21d anchor</span>
        </span>
      </h2>
      <svg id="chart-decay" viewBox="0 0 500 245"></svg>
    </div>
  </div>

  <div class="card">
    <h2>
      <span>Robustness Matrix — Total Net PnL (₹) &amp; Daily-MTM / Monthly Sharpe</span>
      <span class="legend" id="rob-legend">thr = 0 Rs/MWh unless noted · n = 16 months</span>
    </h2>
    <div class="table-wrap" style="max-height:none"><table id="tbl-rob"></table></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2><span>Threshold Sweep (|edge| ≥ ₹/MWh, D1 / 14d &amp; D5 / 14d)</span></h2>
      <div class="table-wrap" style="max-height:none"><table id="tbl-thr"></table></div>
    </div>
    <div class="card">
      <h2><span>Execution, Timing &amp; Exit-Mode Sensitivity (D1 / 14d)</span></h2>
      <div class="table-wrap" style="max-height:none"><table id="tbl-sens"></table></div>
    </div>
  </div>

  <div class="card" style="margin-top:16px">
    <h2>
      <span>Live <code>2026-12</code> Open Status <span class="badge live">LIVE MTM · EXCLUDED FROM BACKTEST STATS</span></span>
      <span class="legend" id="live-asof"></span>
    </h2>
    <div class="live-grid" id="live-kpis"></div>
    <div class="table-wrap" style="max-height:none"><table id="tbl-live"></table></div>
  </div>

  <div class="card">
    <h2><span id="tbl-title">Interactive Trade Ledger (16 Completed Months)</span></h2>
    <div class="table-wrap"><table id="tbl"></table></div>
    <div class="note">
      <strong>Honest Sample &amp; Risk Caveats (<code>n = 16</code> months):</strong>
      Strategy 3 captures a real structural pattern — MCX front-month futures entering a delivery month often stay anchored to
      seasonal/prior expectations while physical IEX DAM has already shifted — which monotonically decays when entering on
      Day 10, 15, or 20. <strong>However:</strong> (1) <code>n = 16</code> monthly observations is small — check the JAX
      20,000-trial bootstrap 95% CI on Monthly Sharpe above; (2) <strong>September 2026</strong> alone contributes
      <code>+₹1,03,145</code> (34% of D1/14d total), though the remaining 15 months still sum positively; (3) Positions stay
      open all month (~20 trading days), exposing capital to sharp intra-month MTM swings (see Daily-MTM Max DD &amp; Worst Single Day);
      (4) Market regimes can flip (notice <code>2025-08→2026-04</code> were 9 consecutive shorts and <code>2026-05→2026-11</code>
      were 7 consecutive longs). Paper-trade alongside strict risk limits and margin buffer (30–40% of notional, not minimum 11–12%).
    </div>
  </div>

  <div class="tooltip" id="tip"></div>

<script>
const DATA = {data_json};
const STRATS = [
  {{ key: "d1_14",    label: "D1 / 14d (Primary)", color: "#3fb950", overlay: true }},
  {{ key: "d1_21",    label: "D1 / 21d",           color: "#58a6ff", overlay: true }},
  {{ key: "d3_14",    label: "D3 / 14d",           color: "#39c5cf", overlay: true }},
  {{ key: "d5_14",    label: "D5 / 14d",           color: "#d29922", overlay: true }},
  {{ key: "d5_21",    label: "D5 / 21d",           color: "#bc8cff", overlay: true }},
  {{ key: "d1_14_t200", label: "D1 / 14d |≥200|",  color: "#f85149", overlay: false }},
];
let activeKey = "d1_14";
const tip = document.getElementById("tip");
const fmtRs = v => (v < 0 ? "-₹" : "₹") + Math.abs(Math.round(v)).toLocaleString("en-IN");
const fmtSignRs = v => (v > 0 ? "+₹" : (v < 0 ? "-₹" : "₹")) + Math.abs(Math.round(v)).toLocaleString("en-IN");
const fmtNum = (v, d=2) => (v > 0 ? "+" : "") + Number(v).toFixed(d);

function mk(tag, attrs, parent) {{
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {{}})) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}}

function showTip(evt, html) {{
  tip.innerHTML = html;
  tip.style.display = "block";
  const x = Math.min(evt.clientX + 14, window.innerWidth - 295);
  const y = Math.min(evt.clientY + 14, window.innerHeight - 130);
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}}
function hideTip() {{ tip.style.display = "none"; }}

function renderTabs() {{
  const el = document.getElementById("tabs");
  el.innerHTML = STRATS.map(s =>
    `<button class="tab ${{s.key===activeKey?"active":""}}" data-k="${{s.key}}">
      <span class="dot" style="background:${{s.color}};margin-right:6px"></span>${{s.label}}
    </button>`
  ).join("");
  el.querySelectorAll(".tab").forEach(b => b.onclick = () => {{ activeKey = b.dataset.k; renderAll(); }});
}}

function renderKPIs() {{
  const s = DATA.variants[activeKey].stats;
  const b = s.boot;
  const cards = [
    ["Total Net PnL", fmtSignRs(s.total_net_rs), s.total_net_rs >= 0 ? "pos" : "neg", `Gross ${{fmtSignRs(s.total_gross_rs)}} · ${{(s.total_net_rs/50).toFixed(0)}} ₹/MWh`],
    ["Ex-Sep '26 PnL", fmtSignRs(s.ex_sep26_rs), s.ex_sep26_rs >= 0 ? "pos" : "neg", `Sep '26 = ${{s.sep26_share_pct}}% of total`],
    ["True Daily Max DD", fmtRs(s.max_dd_rs), "neg", `${{s.dd_peak_date}} → ${{s.dd_trough_date}}`],
    ["Daily-MTM Sharpe", fmtNum(s.daily_sharpe), s.daily_sharpe >= 1 ? "pos" : (s.daily_sharpe > 0 ? "warn" : "neg"), `Active days: ${{fmtNum(s.active_sharpe)}} · Sortino: ${{fmtNum(s.daily_sortino)}}`],
    ["Monthly Sharpe", fmtNum(s.monthly_sharpe), s.monthly_sharpe >= 1 ? "pos" : (s.monthly_sharpe > 0 ? "warn" : "neg"), `95% CI [${{b.sh_ci_lo}}, ${{b.sh_ci_hi}}] · P(>0)=${{b.prob_pos_pct}}%`],
    ["Calmar / Win Rate", `${{fmtNum(s.calmar)}} / ${{s.win_rate_pct}}%`, s.calmar >= 1 ? "pos" : "warn", `${{s.n_trades}} trades · PF ${{s.profit_factor}} · t=${{fmtNum(s.t_stat)}}`],
    ["Worst Single Day", fmtSignRs(s.worst_day_rs), "neg", `${{s.worst_day_date}} (Best: ${{fmtSignRs(s.best_day_rs)}})`],
    ["Spread + Fees RT", fmtRs(-(s.total_spread_rs + s.total_fees_rs)), "", `Sprd ${{fmtRs(s.total_spread_rs)}} + Fees ${{fmtRs(s.total_fees_rs)}}`],
  ];
  document.getElementById("kpis").innerHTML = cards.map(([l, v, cls, h]) =>
    `<div class="kpi"><div class="lbl">${{l}}</div><div class="val ${{cls}}">${{v}}</div><div class="hint">${{h}}</div></div>`
  ).join("");
}}

function renderCumChart() {{
  const svg = document.getElementById("chart-cum");
  svg.innerHTML = "";
  const W = 1000, H = 330, pad = {{ l: 74, r: 22, t: 16, b: 34 }};
  const show = STRATS.filter(s => s.overlay || s.key === activeKey);
  const leg = document.getElementById("cum-legend");
  leg.innerHTML = show.map(s =>
    `<span style="opacity:${{s.key===activeKey?1:0.65}}"><span class="dot" style="background:${{s.color}};height:${{s.key===activeKey?4:2}}px"></span>${{s.label}}</span>`
  ).join("");

  const baseDaily = DATA.variants["d1_14"].daily;
  const N = baseDaily.length;
  let minY = 0, maxY = 0;
  for (const s of show) {{
    for (const r of DATA.variants[s.key].daily) {{
      if (r.cum_rs < minY) minY = r.cum_rs;
      if (r.cum_rs > maxY) maxY = r.cum_rs;
    }}
  }}
  const rangeY = Math.max(maxY - minY, 1000);
  minY -= rangeY * 0.08;
  maxY += rangeY * 0.08;

  const xOf = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const yOf = v => pad.t + (1 - (v - minY) / (maxY - minY)) * (H - pad.t - pad.b);

  // Y grid
  for (let k = 0; k <= 5; k++) {{
    const v = minY + (k / 5) * (maxY - minY);
    const y = yOf(v);
    mk("line", {{ x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#21262d", "stroke-width": 1 }}, svg);
    const tx = mk("text", {{ x: pad.l - 8, y: y + 4, fill: "#8b949e", "font-size": 10.5, "text-anchor": "end" }}, svg);
    tx.textContent = fmtRs(v);
  }}
  // Zero line
  if (minY <= 0 && maxY >= 0) {{
    mk("line", {{ x1: pad.l, x2: W - pad.r, y1: yOf(0), y2: yOf(0), stroke: "#484f58", "stroke-dasharray": "4,3" }}, svg);
  }}
  // X labels (every ~2 months)
  const seenYm = new Set();
  baseDaily.forEach((r, i) => {{
    if (!seenYm.has(r.ym)) {{
      seenYm.add(r.ym);
      if (seenYm.size % 2 === 1 || seenYm.size === 16) {{
        const tx = mk("text", {{ x: xOf(i), y: H - 10, fill: "#8b949e", "font-size": 10.5, "text-anchor": "middle" }}, svg);
        tx.textContent = r.ym;
      }}
      mk("line", {{ x1: xOf(i), x2: xOf(i), y1: pad.t, y2: H - pad.b, stroke: "#1b2028", "stroke-width": 1 }}, svg);
    }}
  }});

  // Draw curves (active on top)
  const ordered = [...show].sort((a, b) => (a.key === activeKey ? 1 : b.key === activeKey ? -1 : 0));
  for (const s of ordered) {{
    const arr = DATA.variants[s.key].daily;
    const isAct = s.key === activeKey;
    const pts = arr.map((r, i) => `${{xOf(i).toFixed(1)}},${{yOf(r.cum_rs).toFixed(1)}}`).join(" ");
    mk("polyline", {{
      fill: "none", stroke: s.color, "stroke-width": isAct ? 2.6 : 1.5,
      opacity: isAct ? 1 : 0.55, points: pts, "stroke-linejoin": "round"
    }}, svg);
    const last = arr[arr.length - 1];
    mk("circle", {{ cx: xOf(arr.length - 1), cy: yOf(last.cum_rs), r: isAct ? 4 : 2.5, fill: s.color }}, svg);
  }}

  // Interactive hover crosshair
  const vline = mk("line", {{ x1: 0, x2: 0, y1: pad.t, y2: H - pad.b, stroke: "#8b949e", "stroke-dasharray": "3,3", opacity: 0 }}, svg);
  const hdot = mk("circle", {{ cx: 0, cy: 0, r: 4.5, fill: "#e6edf3", stroke: "#0d1117", "stroke-width": 1.5, opacity: 0 }}, svg);
  const overlay = mk("rect", {{ x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" }}, svg);

  overlay.onmousemove = e => {{
    const rect = svg.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (W / rect.width);
    const idx = Math.max(0, Math.min(N - 1, Math.round((mx - pad.l) / (W - pad.l - pad.r) * (N - 1))));
    const actArr = DATA.variants[activeKey].daily;
    const r = actArr[idx];
    const x = xOf(idx), y = yOf(r.cum_rs);
    vline.setAttribute("x1", x); vline.setAttribute("x2", x); vline.setAttribute("opacity", 0.7);
    hdot.setAttribute("cx", x); hdot.setAttribute("cy", y); hdot.setAttribute("opacity", 1);
    const sideStr = r.side > 0 ? "LONG" : (r.side < 0 ? "SHORT" : "FLAT");
    showTip(e, `
      <div style="font-weight:600;margin-bottom:3px">${{r.date}} · ${{r.ym}} (${{r.event}})</div>
      <div>Position: <b>${{sideStr}}</b> @ ₹${{r.mark.toLocaleString("en-IN")}}</div>
      <div>Day MTM: <b class="${{r.daily_rs>=0?"pos":"neg"}}">${{fmtSignRs(r.daily_rs)}}</b></div>
      <div>Cumulative: <b>${{fmtSignRs(r.cum_rs)}}</b></div>
      <div>Drawdown: <span class="neg">${{fmtRs(r.dd_rs)}}</span></div>
    `);
  }};
  overlay.onmouseleave = () => {{ vline.setAttribute("opacity", 0); hdot.setAttribute("opacity", 0); hideTip(); }};
}}

function renderDDChart() {{
  const svg = document.getElementById("chart-dd");
  svg.innerHTML = "";
  const v = DATA.variants[activeKey];
  const arr = v.daily;
  const s = v.stats;
  const meta = STRATS.find(x => x.key === activeKey);
  document.getElementById("dd-title").textContent = `Daily-MTM Underwater / Drawdown Curve (₹) — ${{meta.label}}`;
  document.getElementById("dd-legend").innerHTML = `Max DD: <b class="neg">${{fmtRs(s.max_dd_rs)}}</b> (${{s.dd_peak_date}} → ${{s.dd_trough_date}})`;

  const W = 1000, H = 225, pad = {{ l: 74, r: 22, t: 18, b: 30 }};
  const N = arr.length;
  const minY = Math.min(...arr.map(r => r.dd_rs), -5000) * 1.15;
  const maxY = 0;

  const xOf = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const yOf = val => pad.t + (1 - (val - minY) / (maxY - minY)) * (H - pad.t - pad.b);

  for (let k = 0; k <= 4; k++) {{
    const val = minY + (k / 4) * (maxY - minY);
    const y = yOf(val);
    mk("line", {{ x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#21262d", "stroke-width": 1 }}, svg);
    const tx = mk("text", {{ x: pad.l - 8, y: y + 4, fill: "#8b949e", "font-size": 10.5, "text-anchor": "end" }}, svg);
    tx.textContent = fmtRs(val);
  }}

  const poly = arr.map((r, i) => `${{xOf(i).toFixed(1)}},${{yOf(r.dd_rs).toFixed(1)}}`).join(" ");
  const area = `${{xOf(0).toFixed(1)}},${{yOf(0).toFixed(1)}} ${{poly}} ${{xOf(N - 1).toFixed(1)}},${{yOf(0).toFixed(1)}}`;
  mk("polygon", {{ fill: "rgba(248,81,73,0.20)", points: area }}, svg);
  mk("polyline", {{ fill: "none", stroke: "#f85149", "stroke-width": 1.8, points: poly }}, svg);

  // Mark exact Max DD trough
  let ddIdx = 0;
  for (let i = 1; i < N; i++) if (arr[i].dd_rs < arr[ddIdx].dd_rs) ddIdx = i;
  const mx = xOf(ddIdx), my = yOf(arr[ddIdx].dd_rs);
  mk("circle", {{ cx: mx, cy: my, r: 5, fill: "#f85149", stroke: "#0d1117", "stroke-width": 1.5 }}, svg);
  const anchorRight = mx > W - 210;
  const lbl = mk("text", {{
    x: anchorRight ? mx - 10 : mx + 10, y: Math.min(my + 4, H - pad.b - 6),
    fill: "#ffa198", "font-size": 11, "font-weight": 600, "text-anchor": anchorRight ? "end" : "start"
  }}, svg);
  lbl.textContent = `Max DD ${{fmtRs(arr[ddIdx].dd_rs)}} (${{arr[ddIdx].date}})`;

  const seenYm = new Set();
  arr.forEach((r, i) => {{
    if (!seenYm.has(r.ym)) {{
      seenYm.add(r.ym);
      if (seenYm.size % 2 === 1 || seenYm.size === 16) {{
        const tx = mk("text", {{ x: xOf(i), y: H - 9, fill: "#8b949e", "font-size": 10.5, "text-anchor": "middle" }}, svg);
        tx.textContent = r.ym;
      }}
    }}
  }});

  const ov = mk("rect", {{ x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" }}, svg);
  const vline = mk("line", {{ x1: 0, x2: 0, y1: pad.t, y2: H - pad.b, stroke: "#8b949e", "stroke-dasharray": "3,3", opacity: 0 }}, svg);
  ov.onmousemove = e => {{
    const rect = svg.getBoundingClientRect();
    const idx = Math.max(0, Math.min(N - 1, Math.round(((e.clientX - rect.left) * (W / rect.width) - pad.l) / (W - pad.l - pad.r) * (N - 1))));
    const r = arr[idx];
    vline.setAttribute("x1", xOf(idx)); vline.setAttribute("x2", xOf(idx)); vline.setAttribute("opacity", 0.7);
    showTip(e, `<div style="font-weight:600">${{r.date}} (${{r.event}})</div><div>Drawdown: <b class="neg">${{fmtRs(r.dd_rs)}}</b></div><div>Equity: ${{fmtSignRs(r.cum_rs)}}</div>`);
  }};
  ov.onmouseleave = () => {{ vline.setAttribute("opacity", 0); hideTip(); }};
}}

function renderMonthlyChart() {{
  const svg = document.getElementById("chart-mo");
  svg.innerHTML = "";
  const mo = [...DATA.variants[activeKey].monthly];
  // Match live Dec 2026 position if exists
  const p = DATA.variants[activeKey].params;
  const livePos = DATA.live.positions.find(x => x.entry_day === p.entry_day && x.window === p.window);
  if (livePos) {{
    mo.push({{ ym: "2026-12*", pnl_rs: livePos.mtm_rs, traded: true, side: livePos.side, live: true }});
  }}
  const W = 600, H = 245, pad = {{ l: 64, r: 14, t: 18, b: 44 }};
  const maxAbs = Math.max(...mo.map(m => Math.abs(m.pnl_rs)), 10000) * 1.12;
  const minY = -maxAbs * 0.45, maxY = maxAbs;
  const actualMin = Math.min(...mo.map(m => m.pnl_rs), -10000) * 1.18;
  const lo = Math.min(minY, actualMin);
  const yOf = val => pad.t + (1 - (val - lo) / (maxY - lo)) * (H - pad.t - pad.b);
  const y0 = yOf(0);

  for (let k = 0; k <= 4; k++) {{
    const val = lo + (k / 4) * (maxY - lo);
    const y = yOf(val);
    mk("line", {{ x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: "#21262d" }}, svg);
    const tx = mk("text", {{ x: pad.l - 6, y: y + 3.5, fill: "#8b949e", "font-size": 9.5, "text-anchor": "end" }}, svg);
    tx.textContent = fmtRs(val);
  }}
  mk("line", {{ x1: pad.l, x2: W - pad.r, y1: y0, y2: y0, stroke: "#484f58" }}, svg);

  const step = (W - pad.l - pad.r) / mo.length;
  const bw = Math.max(step * 0.68, 8);
  mo.forEach((m, i) => {{
    const cx = pad.l + (i + 0.5) * step;
    const x = cx - bw / 2;
    const y = m.pnl_rs >= 0 ? yOf(m.pnl_rs) : y0;
    const h = Math.max(Math.abs(yOf(m.pnl_rs) - y0), 1.5);
    const fill = m.live ? "#d2992288" : (m.pnl_rs > 0 ? "#3fb950" : (m.pnl_rs < 0 ? "#f85149" : "#484f58"));
    const stroke = m.live ? "#d29922" : "none";
    const rect = mk("rect", {{ x, y, width: bw, height: h, rx: 2, fill, stroke, "stroke-width": m.live ? 1.5 : 0, "stroke-dasharray": m.live ? "3,2" : "" }}, svg);
    rect.onmousemove = e => showTip(e, `<div style="font-weight:600">${{m.ym}} ${{m.live?"(LIVE MTM)":""}}</div><div>Side: ${{m.side}}</div><div>Net PnL: <b class="${{m.pnl_rs>=0?"pos":"neg"}}">${{fmtSignRs(m.pnl_rs)}}</b></div>`);
    rect.onmouseleave = hideTip;

    const tx = mk("text", {{ x: cx, y: H - 18, fill: m.live ? "#d29922" : "#8b949e", "font-size": 8.5, "text-anchor": "end", transform: `rotate(-38 ${{cx}} ${{H - 18}})` }}, svg);
    tx.textContent = m.ym.slice(2);
  }});
}}

function renderDecayChart() {{
  const svg = document.getElementById("chart-decay");
  svg.innerHTML = "";
  const days = [1, 3, 5, 10, 15, 20];
  const s14 = days.map(d => DATA.grid[`d${{d}}_w14`]);
  const s21 = days.map(d => DATA.grid[`d${{d}}_w21`]);
  const W = 500, H = 245, pad = {{ l: 64, r: 16, t: 18, b: 36 }};
  const allV = [...s14, ...s21].map(x => x.total_net_rs);
  const lo = Math.min(...allV, -20000) * 1.15;
  const hi = Math.max(...allV, 20000) * 1.12;
  const yOf = val => pad.t + (1 - (val - lo) / (hi - lo)) * (H - pad.t - pad.b);
  const y0 = yOf(0);

  for (let k = 0; k <= 4; k++) {{
    const val = lo + (k / 4) * (hi - lo);
    mk("line", {{ x1: pad.l, x2: W - pad.r, y1: yOf(val), y2: yOf(val), stroke: "#21262d" }}, svg);
    const tx = mk("text", {{ x: pad.l - 6, y: yOf(val) + 3.5, fill: "#8b949e", "font-size": 9.5, "text-anchor": "end" }}, svg);
    tx.textContent = fmtRs(val);
  }}
  mk("line", {{ x1: pad.l, x2: W - pad.r, y1: y0, y2: y0, stroke: "#484f58", "stroke-dasharray": "3,3" }}, svg);

  const step = (W - pad.l - pad.r) / days.length;
  const bw = step * 0.30;
  days.forEach((d, i) => {{
    const cx = pad.l + (i + 0.5) * step;
    [[s14[i], cx - bw - 1.5, "#3fb950", "14d"], [s21[i], cx + 1.5, "#58a6ff", "21d"]].forEach(([st, x, col, wlbl]) => {{
      const y = st.total_net_rs >= 0 ? yOf(st.total_net_rs) : y0;
      const h = Math.max(Math.abs(yOf(st.total_net_rs) - y0), 1.5);
      const r = mk("rect", {{ x, y, width: bw, height: h, rx: 2, fill: col, opacity: d >= 10 ? 0.55 : 0.92 }}, svg);
      r.onmousemove = e => showTip(e, `<div style="font-weight:600">Entry ≥ Day ${{d}} · ${{wlbl}} Anchor</div><div>Net PnL: <b class="${{st.total_net_rs>=0?"pos":"neg"}}">${{fmtSignRs(st.total_net_rs)}}</b></div><div>Daily Sh: ${{fmtNum(st.daily_sharpe)}} · Mo Sh: ${{fmtNum(st.monthly_sharpe)}}</div><div>Max DD: <span class="neg">${{fmtRs(st.max_dd_rs)}}</span> · WR: ${{st.win_rate_pct}}%</div>`);
      r.onmouseleave = hideTip;
    }});
    const tx = mk("text", {{ x: cx, y: H - 14, fill: d >= 10 ? "#8b949e" : "#e6edf3", "font-size": 10.5, "text-anchor": "middle", "font-weight": d <= 5 ? 600 : 400 }}, svg);
    tx.textContent = `d≥${{d}}`;
  }});
}}

function renderRobustnessTable() {{
  const days = [1, 3, 5, 10, 15, 20];
  const wins = [7, 14, 21, 30];
  let html = `<thead><tr><th class="l">Entry Rule</th>${{wins.map(w => `<th>${{w}}d Anchor (Net ₹ | Daily Sh | Mo Sh | MaxDD)</th>`).join("")}}</tr></thead><tbody>`;
  for (const d of days) {{
    const tag = d <= 5 ? "BOM" : "Control";
    html += `<tr><td class="l"><b>First biz day ≥ ${{d}}</b> <span style="color:#8b949e;font-size:10px">(${{tag}})</span></td>`;
    for (const w of wins) {{
      const s = DATA.grid[`d${{d}}_w${{w}}`];
      const cls = s.total_net_rs >= 200000 ? "cell-pos-hi" : (s.total_net_rs > 0 ? "cell-pos" : "cell-neg");
      html += `<td class="${{cls}}">${{fmtSignRs(s.total_net_rs)}} · ${{fmtNum(s.daily_sharpe)}} / ${{fmtNum(s.monthly_sharpe)}} · ${{fmtRs(s.max_dd_rs)}}</td>`;
    }}
    html += `</tr>`;
  }}
  html += `</tbody>`;
  document.getElementById("tbl-rob").innerHTML = html;
}}

function renderThresholdAndSens() {{
  let thHtml = `<thead><tr><th class="l">Variant</th><th>Thr</th><th>n</th><th>Net PnL</th><th>WR</th><th>D-Sh</th><th>Mo-Sh</th><th>Max DD</th></tr></thead><tbody>`;
  for (const r of DATA.thresholds) {{
    thHtml += `<tr>
      <td class="l">${{r.label}}</td>
      <td>≥${{r.threshold}}</td>
      <td>${{r.n_trades}}</td>
      <td class="${{r.total_net_rs>=0?"pos":"neg"}}"><b>${{fmtSignRs(r.total_net_rs)}}</b></td>
      <td>${{r.win_rate_pct}}%</td>
      <td>${{fmtNum(r.daily_sharpe)}}</td>
      <td>${{fmtNum(r.monthly_sharpe)}}</td>
      <td class="neg">${{fmtRs(r.max_dd_rs)}}</td>
    </tr>`;
  }}
  thHtml += `</tbody>`;
  document.getElementById("tbl-thr").innerHTML = thHtml;

  let sHtml = `<thead><tr><th class="l">Sensitivity Assumption (D1 / 14d)</th><th>Net PnL</th><th>Diff</th><th>D-Sh</th><th>Max DD</th></tr></thead><tbody>`;
  const base = DATA.sensitivities[0].total_net_rs;
  for (const r of DATA.sensitivities) {{
    const diff = r.total_net_rs - base;
    sHtml += `<tr>
      <td class="l">${{r.label}}</td>
      <td class="${{r.total_net_rs>=0?"pos":"neg"}}"><b>${{fmtSignRs(r.total_net_rs)}}</b></td>
      <td class="${{diff===0?"cell-neu":(diff>0?"pos":"neg")}}">${{diff===0?"—":fmtSignRs(diff)}}</td>
      <td>${{fmtNum(r.daily_sharpe)}}</td>
      <td class="neg">${{fmtRs(r.max_dd_rs)}}</td>
    </tr>`;
  }}
  sHtml += `</tbody>`;
  document.getElementById("tbl-sens").innerHTML = sHtml;
}}

function renderLive() {{
  const L = DATA.live;
  document.getElementById("live-asof").textContent = `MCX close: ${{L.last_mcx_date}} · IEX DAM through: ${{L.last_dam_date}} (${{L.n_dam_days}}/31 days)`;
  const kpis = [
    ["ELECDMBL DEC26 Close", `₹${{L.last_mcx_close.toLocaleString("en-IN")}}`, `Sprd ₹${{L.last_mcx_sprd}}`],
    ["MTD Exact DDR (Dec 1–20)", `₹${{L.mtd_ddr_exact.toLocaleString("en-IN")}}`, `Simple: ₹${{L.mtd_simple_mean}} (Bias ${{fmtSignRs(L.mtd_cov_bias).replace("₹","")}})`],
    ["Latest Fair DDR (14d / 21d)", `₹${{Math.round(L.latest_fair_14).toLocaleString("en-IN")}} / ₹${{Math.round(L.latest_fair_21).toLocaleString("en-IN")}}`, `vs Close ₹${{L.last_mcx_close}}`],
  ];
  document.getElementById("live-kpis").innerHTML = kpis.map(([k, v, h]) =>
    `<div class="mini-stat"><div class="k">${{k}}</div><div class="v">${{v}}</div><div class="hint" style="font-size:10.5px;color:#8b949e">${{h}}</div></div>`
  ).join("");

  let html = `<thead><tr><th class="l">Entry Rule</th><th class="l">Entry Date</th><th>Side</th><th>MCX Close</th><th>Fair DDR</th><th>Edge</th><th>Entry Fill</th><th>12-18 Close</th><th>Entry Fee</th><th>Open MTM (₹)</th></tr></thead><tbody>`;
  for (const p of L.positions) {{
    html += `<tr class="live-row">
      <td class="l"><b>${{p.label}}</b></td>
      <td class="l">${{p.entry_date}}</td>
      <td class="${{p.side==="LONG"?"pos":"neg"}}"><b>${{p.side}}</b></td>
      <td>₹${{p.mcx_close}}</td>
      <td>₹${{p.fair_ddr}}</td>
      <td class="${{p.edge>=0?"pos":"neg"}}">${{p.edge>=0?"+":""}}${{p.edge}}</td>
      <td>₹${{p.entry_fill.toFixed(1)}}</td>
      <td>₹${{p.last_close}}</td>
      <td>₹${{p.entry_fee_rs.toFixed(0)}}</td>
      <td class="${{p.mtm_rs>=0?"pos":"neg"}}"><b>${{fmtSignRs(p.mtm_rs)}}</b> (${{p.mtm_mwh>=0?"+":""}}${{p.mtm_mwh}}/MWh)</td>
    </tr>`;
  }}
  html += `</tbody>`;
  document.getElementById("tbl-live").innerHTML = html;
}}

function renderLedger() {{
  const tr = DATA.variants[activeKey].trades;
  const meta = STRATS.find(x => x.key === activeKey);
  document.getElementById("tbl-title").textContent = `Interactive Trade Ledger — ${{meta.label}} (${{tr.length}} trades, 1 lot = 50 MWh)`;
  let html = `<thead><tr>
    <th class="l">Month</th><th class="l">Entry Date</th><th class="l">Side</th>
    <th>MCX Close</th><th>Fair DDR</th><th>Edge</th><th>DDR</th><th>Exp−DDR</th>
    <th>Sprd ₹</th><th>Fee ₹</th><th>Intra DD</th><th>Net PnL (₹)</th><th>Cum (₹)</th>
  </tr></thead><tbody>`;
  for (const t of tr) {{
    html += `<tr>
      <td class="l"><b>${{t.ym}}</b></td>
      <td class="l">${{t.entry_date}}</td>
      <td class="l ${{t.side==="LONG"?"pos":"neg"}}"><b>${{t.side}}</b></td>
      <td>${{t.mcx_close.toFixed(0)}}</td>
      <td>${{t.fair_ddr.toFixed(0)}}</td>
      <td class="${{t.edge>=0?"pos":"neg"}}">${{t.edge>=0?"+":""}}${{t.edge.toFixed(0)}}</td>
      <td>${{t.ddr}}</td>
      <td class="${{Math.abs(t.basis_exp_ddr)>15?"warn":"cell-neu"}}">${{t.basis_exp_ddr>=0?"+":""}}${{t.basis_exp_ddr.toFixed(0)}}</td>
      <td>${{t.spread_rs.toFixed(0)}}</td>
      <td>${{t.fee_rs.toFixed(0)}}</td>
      <td class="neg">${{fmtRs(t.intra_dd_rs)}}</td>
      <td class="${{t.net_rs>=0?"pos":"neg"}}"><b>${{fmtSignRs(t.net_rs)}}</b></td>
      <td>${{fmtSignRs(t.cum_rs)}}</td>
    </tr>`;
  }}
  html += `</tbody>`;
  document.getElementById("tbl").innerHTML = html;
}}

function renderAll() {{
  renderTabs();
  renderKPIs();
  renderCumChart();
  renderDDChart();
  renderMonthlyChart();
  renderDecayChart();
  renderRobustnessTable();
  renderThresholdAndSens();
  renderLive();
  renderLedger();
}}
renderAll();
</script>
</body>
</html>
"""


def main() -> int:
    dam, dam_map, final_ddr, final_ddr_raw, mcx_by_ym = load_data()
    comp_yms = [ym for ym in sorted(mcx_by_ym) if COMP_START_YM <= ym <= COMP_END_YM]
    all_yms = comp_yms + [LIVE_YM]
    dow_cache = build_causal_dow_cache(dam, all_yms)

    assert len(comp_yms) == 16, f"Expected 16 completed months, got {len(comp_yms)}: {comp_yms}"

    # Verify DDR match with known published decimals from agents.md
    known_check = {
        "2025-12": 3932, "2026-02": 3595, "2026-03": 4134, "2026-04": 4920,
        "2026-06": 5168, "2026-07": 4963, "2026-08": 4903, "2026-09": 7234, "2026-10": 6543,
    }
    for k, v in known_check.items():
        assert final_ddr[k] == v, f"DDR mismatch {k}: {final_ddr[k]} != {v} (raw={final_ddr_raw[k]:.2f})"

    # Primary interactive variants
    variants = {
        "d1_14": run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 0.0),
        "d1_21": run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 21, 0.0),
        "d3_14": run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 3, 14, 0.0),
        "d5_14": run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 5, 14, 0.0),
        "d5_21": run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 5, 21, 0.0),
        "d1_14_t200": run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 200.0),
    }

    # Full robustness grid: entry_day in {1,3,5,10,15,20} x window in {7,14,21,30}
    grid: dict[str, dict] = {}
    for eday in [1, 3, 5, 10, 15, 20]:
        for win in [7, 14, 21, 30]:
            res = run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, eday, win, 0.0)
            grid[f"d{eday}_w{win}"] = res["stats"]

    # Threshold sweep for D1/14d and D5/14d
    thresholds = []
    for label, eday, win in [("D1 / 14d", 1, 14), ("D1 / 21d", 1, 21), ("D5 / 14d", 5, 14)]:
        for thr in [0, 100, 200, 300]:
            st = run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, eday, win, float(thr))["stats"]
            thresholds.append({"label": label, "threshold": thr, **st})

    # Sensitivity checks for D1 / 14d
    sensitivities = [
        {"label": "Baseline (entry-day ½ spread, DDR settle, D-1 DAM)", **variants["d1_14"]["stats"]},
        {
            "label": "Month-median ½ spread entry (DDR settle)",
            **run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 0.0, spread_mode="month_median")["stats"],
        },
        {
            "label": "Exit at expiry-day close (pays ½ exit spread + basis)",
            **run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 0.0, exit_mode="expiry_close")["stats"],
        },
        {
            "label": "No D-1 DAM peek (known_end = t only, pre-13:00 IST)",
            **run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 0.0, use_d1_dam=False)["stats"],
        },
        {
            "label": "No DOW adjustment (flat anchor only)",
            **run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 0.0, use_dow=False)["stats"],
        },
        {
            "label": "Zero spread friction (maker/mid entry diagnostic)",
            **run_daily_mtm_backtest(comp_yms, mcx_by_ym, dam_map, final_ddr, dow_cache, 1, 14, 0.0, spread_mode="zero")["stats"],
        },
    ]

    # Live Dec 2026
    live = compute_live_dec2026(mcx_by_ym, dam_map, dow_cache)

    payload = {
        "variants": variants,
        "grid": grid,
        "thresholds": thresholds,
        "sensitivities": sensitivities,
        "live": live,
    }
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render_html(payload), encoding="utf-8")

    # Console summary of exact numbers
    print("=== STRATEGY 3: TRUE DAILY-MTM BACKTEST SUMMARY (2025-08 -> 2026-11, n=16, 1 lot = 50 MWh) ===")
    print(f"{'Variant':<12} {'n':>2} {'Net ₹':>10} {'ExSep26':>10} {'MaxDD ₹':>10} {'D-Sh':>6} {'A-Sh':>6} {'Sort':>6} {'MoSh':>6} {'Calm':>6} {'WR%':>6} {'PF':>5} {'WorstDay':>10} {'MoSh CI':>14}")
    print("-" * 124)
    for k, v in variants.items():
        s = v["stats"]
        b = s["boot"]
        print(
            f"{k:<12} {s['n_trades']:>2} {s['total_net_rs']:>+10,.0f} {s['ex_sep26_rs']:>+10,.0f} "
            f"{s['max_dd_rs']:>10,.0f} {s['daily_sharpe']:>+6.2f} {s['active_sharpe']:>+6.2f} "
            f"{s['daily_sortino']:>+6.2f} {s['monthly_sharpe']:>+6.2f} {s['calmar']:>+6.2f} "
            f"{s['win_rate_pct']:>5.1f}% {s['profit_factor']:>5.2f} {s['worst_day_rs']:>+10,.0f} "
            f"[{b['sh_ci_lo']:+.2f}, {b['sh_ci_hi']:+.2f}]"
        )

    print("\n=== ROBUSTNESS GRID: ENTRY DAY x ANCHOR WINDOW (thr=0) ===")
    for d in [1, 3, 5, 10, 15, 20]:
        parts = []
        for w in [7, 14, 21, 30]:
            s = grid[f"d{d}_w{w}"]
            parts.append(f"{w:2d}d: {s['total_net_rs']:>+9,.0f} (DSh {s['daily_sharpe']:+.2f}, Mo {s['monthly_sharpe']:+.2f})")
        print(f"  d>={d:2d} | " + " | ".join(parts))

    print("\n=== THRESHOLD SWEEP ===")
    for r in thresholds:
        print(
            f"  {r['label']:<9} thr>={r['threshold']:3d} | n={r['n_trades']:2d} | Net={r['total_net_rs']:>+10,.0f} | "
            f"WR={r['win_rate_pct']:5.1f}% | D-Sh={r['daily_sharpe']:+5.2f} | Mo-Sh={r['monthly_sharpe']:+5.2f} | "
            f"MaxDD={r['max_dd_rs']:>9,.0f}"
        )

    print("\n=== SENSITIVITY (D1 / 14d) ===")
    for r in sensitivities:
        print(
            f"  {r['label']:<52} | Net={r['total_net_rs']:>+10,.0f} | D-Sh={r['daily_sharpe']:+5.2f} | "
            f"MaxDD={r['max_dd_rs']:>9,.0f} | Fee={r['total_fees_rs']:>5,.0f} | Sprd={r['total_spread_rs']:>5,.0f}"
        )

    print("\n=== LIVE 2026-12 STATUS (EXCLUDED FROM BACKTEST STATS) ===")
    print(f"  MCX Close ({live['last_mcx_date']}): ₹{live['last_mcx_close']} | IEX DAM ({live['n_dam_days']}/31, thru {live['last_dam_date']}): MTD exact DDR = ₹{live['mtd_ddr_exact']} (simple={live['mtd_simple_mean']}, bias={live['mtd_cov_bias']:+.1f})")
    for p in live["positions"]:
        print(
            f"  {p['label']:<25} | {p['entry_date']} | {p['side']:<5} @ close {p['mcx_close']:.0f} (fill {p['entry_fill']:.1f}) | "
            f"fair={p['fair_ddr']:.0f} (edge {p['edge']:+.0f}) | MTM={p['mtm_rs']:+,.0f} ({p['mtm_mwh']:+.1f}/MWh)"
        )

    print(f"\n=== D1 / 14d MAX DD & WORST/BEST DAY ===")
    s0 = variants["d1_14"]["stats"]
    print(f"  Max DD: ₹{s0['max_dd_rs']:,.0f} ({s0['max_dd_mwh']:.1f}/MWh) from {s0['dd_peak_date']} -> {s0['dd_trough_date']}")
    print(f"  Worst Day: ₹{s0['worst_day_rs']:+,.0f} on {s0['worst_day_date']} ({s0['worst_day_ym']})")
    print(f"  Best Day:  ₹{s0['best_day_rs']:+,.0f} on {s0['best_day_date']} ({s0['best_day_ym']})")
    print(f"  Total Fees: ₹{s0['total_fees_rs']:,.0f} | Total Entry Spread: ₹{s0['total_spread_rs']:,.0f} | Avg Margin (20%): ₹{s0['avg_margin_rs']:,.0f} | Ann ROC: {s0['ann_roc_pct']}%")
    print(f"  Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
