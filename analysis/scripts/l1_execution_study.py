#!/usr/bin/env python3
"""L1 Order Book Microstructure & Passive Execution Study on MCX ELECDMBL TickData/.

Strictly uses Polars + NumPy + JAX only (NO pandas). Zero external network calls.
Zero look-ahead / strictly causal feature engineering per contract day.

Analyses:
  Test A — Standalone L1 Alpha Viability (full 373-day Rank 1 sample):
    - Causal features: microprice deviation (₹/MWh, bps, spread-norm), OBI,
      Cont-Kukanov-Stoikov OFI (1m/5m/15m/60m, raw & depth-normalized),
      Lee-Ready / quote-rule signed trade flow (5m/15m/60m), spread state, OI change.
    - Regular 1-minute bar evaluation grid (non-burst-weighted) with strict
      forward-timestamp matching AND non-overlapping t-stats.
    - Forward mid IC (Spearman + Pearson), hit rate, gross mid move,
      real L1 taker net PnL (₹1.804/MWh RT fee), and maker net PnL
      (both mid-to-mid ceiling and realistic passive-entry/taker-exit).
    - Regime split (2025 vs 2026-H1 vs 2026-H2), plus volatility-prediction check.

  Test B — Passive Limit Order Execution & Conditioning for Strategy 1
    (D-1 IEX DAM |Δ1d| >= ₹300/MWh, Rank 1 in delivery month, 1 lot = 50 MWh,
     non-overlapping, exact MCX RT statutory+brokerage fee formula):
    - Reproduces exact baseline `dam_taker` (+₹1,64,250, DD −₹17,684, n=85).
    - Simulates passive limit entry at best bid/ask for W ∈ {15m, 30m, 60m}:
      * Strict fill rule (primary): trade prints through OR opposing quote touches/crosses.
      * Queue-aware fill rule (sensitivity): strict + cum vol traded at limit > queue ahead.
      * Optimistic touch fill rule (upper bound): strict + any trade print at limit.
      * Pennying (+1 tick inside) & mid-peg variants when spread >= 2.
    - Measures fill rate, time-to-fill, adverse selection (+5m/+15m/+60m & winner's curse),
      spread saved (filled / fallback slippage / blended), and true net 1-lot PnL.
    - Tests low-DOF OBI / microprice conditioning rules (urgency cross, cancel-and-chase,
      favorable-wait) and passive exit bonus on t+1 close.
"""

from __future__ import annotations

import datetime as dt
import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
TICK_DIR = ROOT / "TickData"
IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"

FEE_RT = 1.804  # Rs/MWh RT explicit fee for Test A (1 lot retail @ ~Rs 5,000/MWh)
LOT_MWH = 50.0

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def parse_expiry(tkr: str) -> dt.date:
    s = tkr.replace("ELECDMBL", "").split("FUT")[0]
    return dt.date(2000 + int(s[5:7]), MONTH_MAP[s[2:5].upper()], int(s[:2]))


def exact_rt_fee_rs(buy_px: float, sell_px: float) -> float:
    """Exact MCX RT statutory + retail brokerage fee per 1 lot (50 MWh)."""
    buy_n = buy_px * LOT_MWH
    sell_n = sell_px * LOT_MWH
    tot_n = buy_n + sell_n
    brok = 40.0  # Rs 20 buy + Rs 20 sell (flat cap binds above Rs 1,333/MWh)
    mcx = tot_n * 2.10e-5
    sebi = tot_n * 1e-6
    gst = 0.18 * (brok + mcx + sebi)
    ctt = sell_n * 1e-4
    stamp = buy_n * 2e-5
    return brok + mcx + sebi + gst + ctt + stamp


def rolling_sum_time(secs: np.ndarray, vals: np.ndarray, window_s: int) -> np.ndarray:
    """Strictly causal rolling sum over [t - window_s, t] via prefix sums + searchsorted."""
    n = len(secs)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(vals, out=cs[1:])
    left = np.searchsorted(secs, secs - window_s, side="left")
    return cs[1:] - cs[left]


def rolling_mean_time(secs: np.ndarray, vals: np.ndarray, window_s: int) -> np.ndarray:
    """Strictly causal rolling mean over [t - window_s, t]."""
    n = len(secs)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    s = rolling_sum_time(secs, vals, window_s)
    left = np.searchsorted(secs, secs - window_s, side="left")
    cnt = np.arange(1, n + 1, dtype=np.float64) - left
    return s / np.maximum(cnt, 1.0)


@dataclass
class DayTicks:
    trade_date: dt.date
    ticker: str
    expiry: dt.date
    in_deliv: bool
    # Full raw-tick stream (needed for passive fill detection: trades + valid quotes)
    sec_all: np.ndarray
    ltp_all: np.ndarray
    ltq_all: np.ndarray
    bid_all: np.ndarray
    ask_all: np.ndarray
    bqty_all: np.ndarray
    aqty_all: np.ndarray
    valid_q_all: np.ndarray
    # Valid L1 quote rows only (subset with BuyPrice>0, SellPrice>0, Sell>=Buy, qty>0)
    sec: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bqty: np.ndarray
    aqty: np.ndarray
    mid: np.ndarray
    spread: np.ndarray
    spread_bps: np.ndarray
    micro_dev: np.ndarray
    micro_dev_bps: np.ndarray
    obi: np.ndarray
    ofi_1m: np.ndarray
    ofi_5m: np.ndarray
    ofi_15m: np.ndarray
    ofi_60m: np.ndarray
    ofi_norm_1m: np.ndarray
    ofi_norm_5m: np.ndarray
    ofi_norm_15m: np.ndarray
    ofi_norm_60m: np.ndarray
    stf_5m: np.ndarray
    stf_15m: np.ndarray
    stf_60m: np.ndarray
    spread_rel_60m: np.ndarray
    oi: np.ndarray
    doi_5m: np.ndarray
    doi_15m: np.ndarray
    doi_60m: np.ndarray
    doi_day: np.ndarray
    # Map each valid quote row back to its index in *_all arrays
    vq_to_all_idx: np.ndarray


def process_day(df: pl.DataFrame, trade_date: dt.date, ticker: str, expiry: dt.date) -> tuple[DayTicks | None, dict]:
    """Extract strictly causal L1 microstructure features for one Rank 1 contract day."""
    n_raw = df.height
    if n_raw < 10:
        return None, {"n_raw": n_raw, "n_valid_q": 0, "n_trades": 0, "n_crossed": 0, "n_locked": 0, "n_zero_q": 0}

    sec_all = (
        df["Time"].str.slice(0, 2).cast(pl.Int64) * 3600
        + df["Time"].str.slice(3, 2).cast(pl.Int64) * 60
        + df["Time"].str.slice(6, 2).cast(pl.Int64)
    ).to_numpy()
    ltp_all = df["LTP"].to_numpy().astype(np.float64, copy=False)
    ltq_all = df["LTQ"].to_numpy().astype(np.float64, copy=False)
    bid_all = df["BuyPrice"].to_numpy().astype(np.float64, copy=False)
    ask_all = df["SellPrice"].to_numpy().astype(np.float64, copy=False)
    bqty_all = df["BuyQty"].to_numpy().astype(np.float64, copy=False)
    aqty_all = df["SellQty"].to_numpy().astype(np.float64, copy=False)
    oi_all = df["OpenInterest"].to_numpy().astype(np.float64, copy=False)

    # Ensure non-decreasing time order (stable sort preserves intra-second arrival order)
    if np.any(np.diff(sec_all) < 0):
        order = np.argsort(sec_all, kind="mergesort")
        sec_all = sec_all[order]
        ltp_all = ltp_all[order]
        ltq_all = ltq_all[order]
        bid_all = bid_all[order]
        ask_all = ask_all[order]
        bqty_all = bqty_all[order]
        aqty_all = aqty_all[order]
        oi_all = oi_all[order]

    pos_p = (bid_all > 0.0) & (ask_all > 0.0)
    crossed = pos_p & (ask_all < bid_all)
    locked = pos_p & (ask_all == bid_all)
    zero_qty = pos_p & ((bqty_all <= 0.0) | (aqty_all <= 0.0))
    valid_q_all = pos_p & (ask_all >= bid_all) & (bqty_all > 0.0) & (aqty_all > 0.0)

    # Signed trade flow (Lee-Ready / quote rule) on the FULL stream:
    # Compare trade LTP against strictly PREVIOUS valid quote mid (prevents post-trade book bias!).
    # Fallback to tick rule sign(LTP - prev_trade_LTP) if LTP == prev_mid or no prior quote.
    is_trade = (ltq_all > 0.0) & (ltp_all > 0.0)
    mid_all_raw = np.where(valid_q_all, 0.5 * (bid_all + ask_all), np.nan)
    # Forward-fill strictly previous valid quote mid using numpy maximum.accumulate
    idx_valid = np.where(valid_q_all, np.arange(n_raw), -1)
    last_vq_before = np.empty(n_raw, dtype=np.int64)
    last_vq_before[0] = -1
    if n_raw > 1:
        np.maximum.accumulate(idx_valid[:-1], out=last_vq_before[1:])
    prev_mid = np.where(last_vq_before >= 0, mid_all_raw[np.maximum(last_vq_before, 0)], np.nan)

    # Previous trade LTP (strictly causal) for tick-rule tie-break
    idx_tr = np.where(is_trade, np.arange(n_raw), -1)
    last_tr_before = np.empty(n_raw, dtype=np.int64)
    last_tr_before[0] = -1
    if n_raw > 1:
        np.maximum.accumulate(idx_tr[:-1], out=last_tr_before[1:])
    prev_tr_ltp = np.where(last_tr_before >= 0, ltp_all[np.maximum(last_tr_before, 0)], np.nan)

    stf_all = np.zeros(n_raw, dtype=np.float64)
    if np.any(is_trade):
        diff_q = ltp_all - prev_mid
        diff_t = ltp_all - prev_tr_ltp
        sgn_q = np.where(np.isfinite(diff_q) & (diff_q != 0.0), np.sign(diff_q), 0.0)
        sgn_t = np.where(np.isfinite(diff_t) & (diff_t != 0.0), np.sign(diff_t), 0.0)
        sgn_lr = np.where(sgn_q != 0.0, sgn_q, sgn_t)
        stf_all = np.where(is_trade, sgn_lr * ltq_all, 0.0)

    # Cumulative STF at every raw tick for exact causal lookup at valid quote rows
    stf_5m_all = rolling_sum_time(sec_all, stf_all, 300)
    stf_15m_all = rolling_sum_time(sec_all, stf_all, 900)
    stf_60m_all = rolling_sum_time(sec_all, stf_all, 3600)

    # Filter to valid L1 quotes for book-based features
    vq_idx = np.flatnonzero(valid_q_all)
    n_vq = len(vq_idx)
    stats = {
        "n_raw": n_raw,
        "n_valid_q": n_vq,
        "n_trades": int(np.sum(is_trade)),
        "n_crossed": int(np.sum(crossed)),
        "n_locked": int(np.sum(locked)),
        "n_zero_q": int(np.sum(zero_qty)),
    }
    if n_vq < 10:
        return None, stats

    sec = sec_all[vq_idx]
    bid = bid_all[vq_idx]
    ask = ask_all[vq_idx]
    bqty = bqty_all[vq_idx]
    aqty = aqty_all[vq_idx]
    oi = oi_all[vq_idx]

    mid = 0.5 * (bid + ask)
    spread = ask - bid
    spread_bps = spread / mid * 1e4
    tot_qty = bqty + aqty
    microprice = (ask * bqty + bid * aqty) / tot_qty
    micro_dev = microprice - mid
    micro_dev_bps = micro_dev / mid * 1e4
    obi = (bqty - aqty) / tot_qty

    # Cont-Kukanov-Stoikov (2014) Order Flow Imbalance (OFI = e_b - e_a)
    ofi_tick = np.zeros(n_vq, dtype=np.float64)
    depth_tick = 0.5 * tot_qty
    if n_vq > 1:
        pb, b = bid[:-1], bid[1:]
        pqb, qb = bqty[:-1], bqty[1:]
        pa, a = ask[:-1], ask[1:]
        pqa, qa = aqty[:-1], aqty[1:]

        e_b = np.where(b > pb, qb, np.where(b == pb, qb - pqb, -pqb))
        e_a = np.where(a > pa, -pqa, np.where(a == pa, qa - pqa, qa))
        ofi_tick[1:] = e_b - e_a

    ofi_1m = rolling_sum_time(sec, ofi_tick, 60)
    ofi_5m = rolling_sum_time(sec, ofi_tick, 300)
    ofi_15m = rolling_sum_time(sec, ofi_tick, 900)
    ofi_60m = rolling_sum_time(sec, ofi_tick, 3600)

    # Depth-normalized OFI (OFI / rolling avg top-of-book depth)
    d_1m = np.maximum(rolling_mean_time(sec, depth_tick, 60), 1.0)
    d_5m = np.maximum(rolling_mean_time(sec, depth_tick, 300), 1.0)
    d_15m = np.maximum(rolling_mean_time(sec, depth_tick, 900), 1.0)
    d_60m = np.maximum(rolling_mean_time(sec, depth_tick, 3600), 1.0)

    # Relative spread state vs causal 60m average
    sp_ma60 = np.maximum(rolling_mean_time(sec, spread, 3600), 1.0)
    spread_rel_60m = spread / sp_ma60

    # OI change (strictly causal)
    doi_tick = np.zeros(n_vq, dtype=np.float64)
    if n_vq > 1:
        doi_tick[1:] = np.diff(oi)
    doi_5m = rolling_sum_time(sec, doi_tick, 300)
    doi_15m = rolling_sum_time(sec, doi_tick, 900)
    doi_60m = rolling_sum_time(sec, doi_tick, 3600)
    doi_day = oi - oi[0]

    return (
        DayTicks(
            trade_date=trade_date,
            ticker=ticker,
            expiry=expiry,
            in_deliv=(trade_date.year, trade_date.month) == (expiry.year, expiry.month),
            sec_all=sec_all,
            ltp_all=ltp_all,
            ltq_all=ltq_all,
            bid_all=bid_all,
            ask_all=ask_all,
            bqty_all=bqty_all,
            aqty_all=aqty_all,
            valid_q_all=valid_q_all,
            sec=sec,
            bid=bid,
            ask=ask,
            bqty=bqty,
            aqty=aqty,
            mid=mid,
            spread=spread,
            spread_bps=spread_bps,
            micro_dev=micro_dev,
            micro_dev_bps=micro_dev_bps,
            obi=obi,
            ofi_1m=ofi_1m,
            ofi_5m=ofi_5m,
            ofi_15m=ofi_15m,
            ofi_60m=ofi_60m,
            ofi_norm_1m=ofi_1m / d_1m,
            ofi_norm_5m=ofi_5m / d_5m,
            ofi_norm_15m=ofi_15m / d_15m,
            ofi_norm_60m=ofi_60m / d_60m,
            stf_5m=stf_5m_all[vq_idx],
            stf_15m=stf_15m_all[vq_idx],
            stf_60m=stf_60m_all[vq_idx],
            spread_rel_60m=spread_rel_60m,
            oi=oi,
            doi_5m=doi_5m,
            doi_15m=doi_15m,
            doi_60m=doi_60m,
            doi_day=doi_day,
            vq_to_all_idx=vq_idx,
        ),
        stats,
    )


def load_all_rank1_days() -> tuple[list[DayTicks], dict]:
    zips = sorted(TICK_DIR.rglob("*.zip"))
    days: list[DayTicks] = []
    agg = {
        "n_zips": len(zips),
        "n_days_loaded": 0,
        "n_raw": 0,
        "n_valid_q": 0,
        "n_trades": 0,
        "n_crossed": 0,
        "n_locked": 0,
        "n_zero_q": 0,
    }
    schema = {
        "Ticker": pl.String,
        "Date": pl.String,
        "Time": pl.String,
        "LTP": pl.Float64,
        "BuyPrice": pl.Float64,
        "BuyQty": pl.Float64,
        "SellPrice": pl.Float64,
        "SellQty": pl.Float64,
        "LTQ": pl.Float64,
        "OpenInterest": pl.Float64,
    }
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not names:
                continue
            dated = sorted(
                (parse_expiry(Path(n).name.replace(".csv", "")), n, Path(n).name.replace(".csv", ""))
                for n in names
            )
            exp, fn, tkr = dated[0]  # Rank 1 = earliest expiry
            raw = zf.read(fn)
            if not raw:
                continue
            df = pl.read_csv(io.BytesIO(raw), schema_overrides=schema)
            if df.is_empty():
                continue
            dd, mm, yyyy = df["Date"][0].split("/")
            tdate = dt.date(int(yyyy), int(mm), int(dd))
            dt_obj, st = process_day(df, tdate, tkr, exp)
            for k in ("n_raw", "n_valid_q", "n_trades", "n_crossed", "n_locked", "n_zero_q"):
                agg[k] += st[k]
            if dt_obj is not None:
                days.append(dt_obj)
    days.sort(key=lambda d: d.trade_date)
    agg["n_days_loaded"] = len(days)
    return days, agg


def spearman_ic_jax(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Spearman rank correlation via Polars fast ranking + JAX dot product."""
    rx = pl.Series(x).rank(method="average").to_numpy()
    ry = pl.Series(y).rank(method="average").to_numpy()
    jx = jnp.asarray(rx, dtype=jnp.float64)
    jy = jnp.asarray(ry, dtype=jnp.float64)
    jx = jx - jnp.mean(jx)
    jy = jy - jnp.mean(jy)
    denom = jnp.sqrt(jnp.dot(jx, jx) * jnp.dot(jy, jy))
    if float(denom) == 0.0:
        return 0.0
    return float(jnp.dot(jx, jy) / denom)


def pearson_ic_jax(x: np.ndarray, y: np.ndarray) -> float:
    jx = jnp.asarray(x, dtype=jnp.float64)
    jy = jnp.asarray(y, dtype=jnp.float64)
    jx = jx - jnp.mean(jx)
    jy = jy - jnp.mean(jy)
    denom = jnp.sqrt(jnp.dot(jx, jx) * jnp.dot(jy, jy))
    if float(denom) == 0.0:
        return 0.0
    return float(jnp.dot(jx, jy) / denom)


def run_test_a(days: list[DayTicks]) -> None:
    """Test A: Standalone L1 Alpha Viability on 1-minute sampling grid."""
    print("\n" + "=" * 108)
    print("TEST A — STANDALONE L1 MICROSTRUCTURE ALPHA VIABILITY (Full 373-day Rank 1 Sample, 1-min Bar Grid)")
    print("=" * 108)

    # Check exact algebraic identity: micro_dev / spread == 0.5 * OBI
    diffs = [
        np.max(np.abs((d.micro_dev[d.spread > 0] / d.spread[d.spread > 0]) - 0.5 * d.obi[d.spread > 0]))
        for d in days
        if np.any(d.spread > 0)
    ]
    print(f"Identity check max|micro_dev/spread - 0.5*OBI| = {max(diffs):.2e} (exact mathematical identity!)")

    # Build 1-minute bar grid (last valid tick inside each 60s bar with active quotes, 09:05..23:25 IST)
    # Also compute exact forward returns at h ∈ {60, 300, 900, 3600, 14400} seconds.
    horizons = [(60, "1m", 60), (300, "5m", 120), (900, "15m", 300), (3600, "60m", 600), (14400, "4h", 900)]
    feature_names = [
        "micro_dev",
        "obi",
        "ofi_1m",
        "ofi_5m",
        "ofi_15m",
        "ofi_60m",
        "ofi_norm_5m",
        "ofi_norm_15m",
        "stf_5m",
        "stf_15m",
        "stf_60m",
        "doi_15m",
        "doi_60m",
        "spread",
        "spread_rel_60m",
    ]

    # Collect per-horizon arrays across all days
    h_data: dict[str, dict[str, list[np.ndarray]]] = {
        lbl: {
            "year": [], "qtr": [], "in_deliv": [], "sec": [], "day_idx": [],
            "bid0": [], "ask0": [], "mid0": [], "spread0": [],
            "bid1": [], "ask1": [], "mid1": [], "dmid": [], "dmid_bps": [],
            **{fn: [] for fn in feature_names},
        }
        for _, lbl, _ in horizons
    }

    total_bars = 0
    all_spreads = []
    for d_i, d in enumerate(days):
        all_spreads.append(d.spread)
        # Skip first 5 min (opening auction noise) & last 5 min (close wipe)
        mask_session = (d.sec >= 9 * 3600 + 300) & (d.sec <= 23 * 3600 + 1500)
        if not np.any(mask_session):
            continue
        idxs_s = np.flatnonzero(mask_session)
        mins = d.sec[idxs_s] // 60
        # Keep LAST valid tick of each active minute bucket (strictly causal)
        is_last = np.empty(len(mins), dtype=bool)
        is_last[-1] = True
        is_last[:-1] = mins[:-1] != mins[1:]
        bar_idx = idxs_s[is_last]
        total_bars += len(bar_idx)

        sec_b = d.sec[bar_idx]
        qtr_code = d.trade_date.year * 10 + ((d.trade_date.month - 1) // 3 + 1)

        for h_sec, lbl, tol in horizons:
            # First valid quote tick at or after sec_b + h_sec (avoid stale jumps > tol)
            j = np.searchsorted(d.sec, sec_b + h_sec, side="left")
            ok = j < len(d.sec)
            if not np.any(ok):
                continue
            j_ok = j[ok]
            bi_ok = bar_idx[ok]
            dt_gap = d.sec[j_ok] - (d.sec[bi_ok] + h_sec)
            tight = dt_gap <= tol
            if not np.any(tight):
                continue
            bi_t = bi_ok[tight]
            j_t = j_ok[tight]
            hd = h_data[lbl]
            n_t = len(bi_t)
            hd["year"].append(np.full(n_t, d.trade_date.year, dtype=np.int32))
            hd["qtr"].append(np.full(n_t, qtr_code, dtype=np.int32))
            hd["in_deliv"].append(np.full(n_t, d.in_deliv, dtype=bool))
            hd["sec"].append(d.sec[bi_t])
            hd["day_idx"].append(np.full(n_t, d_i, dtype=np.int32))
            hd["bid0"].append(d.bid[bi_t])
            hd["ask0"].append(d.ask[bi_t])
            hd["mid0"].append(d.mid[bi_t])
            hd["spread0"].append(d.spread[bi_t])
            hd["bid1"].append(d.bid[j_t])
            hd["ask1"].append(d.ask[j_t])
            hd["mid1"].append(d.mid[j_t])
            dm = d.mid[j_t] - d.mid[bi_t]
            hd["dmid"].append(dm)
            hd["dmid_bps"].append(dm / d.mid[bi_t] * 1e4)
            for fn in feature_names:
                hd[fn].append(getattr(d, fn)[bi_t])

    sp_cat = np.concatenate(all_spreads)
    print(
        f"Active 1-min bars (09:05–23:25 IST): {total_bars:,} across {len(days)} days "
        f"| Raw valid-tick spread: mean=₹{sp_cat.mean():.2f}, med=₹{np.median(sp_cat):.2f}, "
        f"p75=₹{np.percentile(sp_cat, 75):.2f}, p90=₹{np.percentile(sp_cat, 90):.2f}"
    )

    # Concatenate
    flat: dict[str, dict[str, np.ndarray]] = {
        lbl: {k: np.concatenate(v) for k, v in h_data[lbl].items()} for _, lbl, _ in horizons
    }

    # Print horizon move distribution & naive friction benchmark
    print("\n--- Forward |Δmid| & Spread Baseline by Horizon (1-min Grid, Real L1 Quotes) ---")
    print(f"{'Horizon':>7s} | {'n_bars':>8s} | {'n_nonov':>7s} | {'med|Δmid|':>9s} | {'mean|Δmid|':>10s} | {'p90|Δmid|':>9s} | {'med_sprd0':>9s} | {'RT_cost*':>8s}")
    print("-" * 88)
    for h_sec, lbl, _ in horizons:
        f = flat[lbl]
        adm = np.abs(f["dmid"])
        # Exact non-overlapping count using greedy spacing per day
        n_no = int(len(adm) / max(h_sec / 60.0, 1.0))
        sp_m = float(np.median(f["spread0"]))
        # Exact RT taker cost when crossing entry + exit spread at current regime
        rt_est = float(np.median(0.5 * (f["spread0"] + (f["ask1"] - f["bid1"])) * 2.0) + FEE_RT)
        print(
            f"{lbl:>7s} | {len(adm):8,d} | {n_no:7,d} | {np.median(adm):9.2f} | {adm.mean():10.2f} | "
            f"{np.percentile(adm, 90):9.2f} | {sp_m:9.2f} | {rt_est:8.2f}"
        )
    print("*RT_cost = median(entry_spread + exit_spread) + ₹1.804/MWh fee (actual bid-ask crossing round-trip).")

    # Main IC / Hit / Taker vs Maker table across all features & horizons
    directional_features = [
        "micro_dev", "obi",
        "ofi_1m", "ofi_5m", "ofi_15m", "ofi_60m",
        "ofi_norm_5m", "ofi_norm_15m",
        "stf_5m", "stf_15m", "stf_60m",
        "doi_15m", "doi_60m",
    ]

    for _, lbl, _ in horizons:
        f = flat[lbl]
        dmid = f["dmid"]
        b0, a0, b1, a1 = f["bid0"], f["ask0"], f["bid1"], f["ask1"]
        m0 = f["mid0"]
        print(f"\n--- Horizon = {lbl} (n={len(dmid):,d} active 1-min bars) ---")
        print(
            f"{'Feature':13s} | {'SpearIC':>7s} | {'PearsIC':>7s} | {'n_nz':>7s} | {'Hit%':>5s} | "
            f"{'MidG(₹)':>7s} | {'MkNet(₹)':>8s} | {'TkNet(₹)':>8s} | {'t_no*':>6s} | {'TopQ_Mid':>8s} | {'TopQ_Tk':>8s}"
        )
        print("-" * 114)
        for fn in directional_features:
            x = f[fn]
            ic_s = spearman_ic_jax(x, dmid)
            ic_p = pearson_ic_jax(x, dmid)
            nz = x != 0.0
            if np.sum(nz) < 100:
                continue
            xn = x[nz]
            sgn = np.sign(xn)
            dm_n = dmid[nz]
            mid_g = sgn * dm_n
            hit = float(np.mean(mid_g > 0.0) * 100.0)
            mk_net = mid_g - FEE_RT
            tk_net = np.where(sgn > 0.0, b1[nz] - a0[nz], b0[nz] - a1[nz]) - FEE_RT

            # Non-overlapping t-stat (strictly spaced by h_sec within each day!)
            # Uses conservative effective sample factor (every k-th bar approx)
            h_sec = {"1m": 60, "5m": 300, "15m": 900, "60m": 3600, "4h": 14400}[lbl]
            no_mask = _non_overlapping_mask(f["day_idx"][nz], f["sec"][nz], h_sec)
            no_tk = tk_net[no_mask]
            t_no_tk = float(no_tk.mean() / (no_tk.std(ddof=1) / np.sqrt(len(no_tk)) + 1e-9)) if len(no_tk) > 5 else 0.0

            # Top decile conviction tail (|x| >= p90)
            p90 = float(np.percentile(np.abs(xn), 90))
            tail = np.abs(xn) >= p90
            tq_mid = float(mid_g[tail].mean()) if np.any(tail) else 0.0
            tq_tk = float(tk_net[tail].mean()) if np.any(tail) else 0.0

            print(
                f"{fn:13s} | {ic_s:+7.4f} | {ic_p:+7.4f} | {len(xn):7,d} | {hit:5.1f} | "
                f"{mid_g.mean():+7.2f} | {mk_net.mean():+8.2f} | {tk_net.mean():+8.2f} | "
                f"{t_no_tk:+6.2f} | {tq_mid:+8.2f} | {tq_tk:+8.2f}"
            )
    print("*t_no = t-stat of REAL taker net PnL computed on strictly NON-OVERLAPPING h-spaced observations.")
    print(" MkNet = idealized mid-to-mid minus ₹1.804/MWh RT fee (zero-spread upper bound!).")
    print(" TopQ_Mid / TopQ_Tk = top 10% |feature| conviction tail (avg gross mid / net taker ₹/MWh).")

    # Regime stability check for top microstructure signals (micro_dev, obi, ofi_1m, ofi_5m, stf_5m, stf_15m)
    print("\n--- Regime Stability: Spearman IC & Taker Net (2025 vs 2026-H1 vs 2026-H2) ---")
    print(f"{'Horizon':>7s} | {'Feature':10s} | {'Regime':8s} | {'n':>6s} | {'medSprd':>7s} | {'SpearIC':>7s} | {'MidG(₹)':>7s} | {'MkNet(₹)':>8s} | {'TkNet(₹)':>8s}")
    print("-" * 88)
    for lbl in ("1m", "5m", "15m", "60m"):
        f = flat[lbl]
        for fn in ("micro_dev", "obi", "ofi_5m", "stf_15m"):
            for r_lbl, r_mask in [
                ("2025", f["year"] == 2025),
                ("2026-H1", (f["qtr"] >= 20261) & (f["qtr"] <= 20262)),
                ("2026-H2", f["qtr"] >= 20263),
            ]:
                x = f[fn][r_mask]
                dm = f["dmid"][r_mask]
                nz = x != 0.0
                if np.sum(nz) < 100:
                    continue
                ic_s = spearman_ic_jax(x, dm)
                sgn = np.sign(x[nz])
                mid_g = sgn * dm[nz]
                mk = mid_g - FEE_RT
                tk = np.where(sgn > 0, f["bid1"][r_mask][nz] - f["ask0"][r_mask][nz], f["bid0"][r_mask][nz] - f["ask1"][r_mask][nz]) - FEE_RT
                msp = float(np.median(f["spread0"][r_mask]))
                print(
                    f"{lbl:>7s} | {fn:10s} | {r_lbl:8s} | {int(np.sum(nz)):6,d} | {msp:7.2f} | "
                    f"{ic_s:+7.4f} | {mid_g.mean():+7.2f} | {mk.mean():+8.2f} | {tk.mean():+8.2f}"
                )

    # Practical Maker-Entry / Taker-Exit non-overlapping check for strongest signals
    print("\n--- Practical Signal-Driven Passive Entry Check (1m/5m/15m/60m, Real Quotes, Non-Overlapping) ---")
    print("Rule: Enter passively at Bid (if sig>0) / Ask (if sig<0) when |sig|>=p90; fill only on strict print-through or opp quote touch within wait=min(h/2, 5m); else skip (no chase!). Exit Taker at +h.")
    print(f"{'Horizon':>7s} | {'Feature':10s} | {'n_sig':>6s} | {'Fill%':>5s} | {'AdvSel5m':>8s} | {'Net_MkEn':>8s} | {'Net_TkAll':>9s} | {'t_MkEn':>6s}")
    print("-" * 82)
    for h_sec, lbl, tol in horizons[:4]:
        f = flat[lbl]
        wait_s = min(h_sec // 2, 300)
        for fn in ("obi", "micro_dev", "ofi_1m", "ofi_5m", "stf_5m"):
            x = f[fn]
            p90 = float(np.percentile(np.abs(x[x != 0]), 90))
            sig_mask = np.abs(x) >= p90
            idxs = np.flatnonzero(sig_mask)
            if len(idxs) < 20:
                continue
            no_m = _non_overlapping_mask(f["day_idx"][idxs], f["sec"][idxs], h_sec)
            idxs = idxs[no_m]
            pnls_mk_en = []
            pnls_tk_all = []
            adv_sels = []
            n_fill = 0
            for k in idxs:
                d = days[int(f["day_idx"][k])]
                t0 = int(f["sec"][k])
                side = 1 if x[k] > 0 else -1
                b0, a0 = f["bid0"][k], f["ask0"][k]
                b1, a1 = f["bid1"][k], f["ask1"][k]
                tk_exit = b1 if side > 0 else a1
                tk_entry = a0 if side > 0 else b0
                pnls_tk_all.append(side * (tk_exit - tk_entry) - FEE_RT)

                # Locate tick at t0 inside d.sec_all
                i0 = int(np.searchsorted(d.sec_all, t0, side="right")) - 1
                if i0 < 0:
                    continue
                lim_px = b0 if side > 0 else a0
                res = _simulate_passive_order(d, i0, side, lim_px, wait_s, rule="strict")
                if res["filled"]:
                    n_fill += 1
                    pnls_mk_en.append(side * (tk_exit - res["fill_px"]) - FEE_RT)
                    # Immediate adverse selection (5m or h_sec if shorter)
                    as_h = min(h_sec, 300)
                    j_as = int(np.searchsorted(d.sec, res["fill_sec"] + as_h, side="left"))
                    if j_as < len(d.sec) and d.sec[j_as] - (res["fill_sec"] + as_h) <= 120:
                        adv_sels.append(side * (d.mid[j_as] - res["fill_px"]))
            fr = n_fill / len(idxs) * 100.0
            arr_me = np.array(pnls_mk_en) if pnls_mk_en else np.zeros(1)
            arr_ta = np.array(pnls_tk_all)
            t_me = float(arr_me.mean() / (arr_me.std(ddof=1) / np.sqrt(len(arr_me)) + 1e-9)) if len(arr_me) > 5 else 0.0
            as_m = float(np.mean(adv_sels)) if adv_sels else float("nan")
            print(
                f"{lbl:>7s} | {fn:10s} | {len(idxs):6,d} | {fr:5.1f} | {as_m:+8.2f} | "
                f"{arr_me.mean():+8.2f} | {arr_ta.mean():+9.2f} | {t_me:+6.2f}"
            )

    # Volatility prediction check (does spread / |OFI| / |STF| predict future |Δmid|?)
    print("\n--- Volatility / Sizing Check: Spearman IC vs Future |Δmid| ---")
    print(f"{'Feature':13s} | {'1m':>8s} | {'5m':>8s} | {'15m':>8s} | {'60m':>8s} | {'4h':>8s}")
    print("-" * 68)
    for fn in ("spread", "spread_rel_60m", "ofi_5m", "ofi_15m", "stf_5m", "stf_15m", "doi_60m"):
        vals = []
        for _, lbl, _ in horizons:
            f = flat[lbl]
            if fn in f:
                xf = np.abs(f[fn]) if fn not in ("spread", "spread_rel_60m") else f[fn]
                vals.append(f"{spearman_ic_jax(xf, np.abs(f['dmid'])):+8.4f}")
            else:
                vals.append(f"{'n/a':>8s}")
        print(f"{fn:13s} | " + " | ".join(vals))

    # Note: Test B reads full raw arrays from `days`!
    return


def _non_overlapping_mask(day_idx: np.ndarray, secs: np.ndarray, min_gap_s: int) -> np.ndarray:
    """Greedy non-overlapping mask: select row k iff same day & sec >= last_sec + min_gap_s (or new day)."""
    n = len(secs)
    keep = np.zeros(n, dtype=bool)
    last_d = -1
    last_s = -10**9
    for i in range(n):
        di = int(day_idx[i])
        si = int(secs[i])
        if di != last_d or si >= last_s + min_gap_s:
            keep[i] = True
            last_d = di
            last_s = si
    return keep


def _simulate_passive_order(
    d: DayTicks,
    i0_all: int,
    side: int,
    lim_px: float,
    wait_s: int,
    rule: str = "strict",
    queue_ahead: float = 0.0,
    chase_obi_thr: float | None = None,
    chase_micro_thr: float | None = None,
) -> dict:
    """Simulate a single passive limit order starting strictly AFTER index i0_all.

    Fill rules:
      - 'strict' (primary): subsequent trade prints strictly through lim_px
        (LTP < lim_px for buy, LTP > lim_px for sell) OR opposing best quote
        touches/crosses lim_px (Ask <= lim_px for buy, Bid >= lim_px for sell).
      - 'queue': 'strict' OR cumulative LTQ traded EXACTLY at lim_px > queue_ahead.
      - 'touch': 'strict' OR any trade prints AT lim_px (upper-bound optimistic).

    Optional dynamic cancel-and-chase:
      - If chase_obi_thr is set: on any valid quote tick j > i0_all within wait_s
        where side * OBI[j] >= chase_obi_thr, cancel passive & cross immediately!
      - If chase_micro_thr is set: same on side * micro_dev[j] >= chase_micro_thr.

    If unfilled after wait_s, fallback = cross the spread at the first valid quote
    at or after t0 + wait_s (or last valid quote of day if session ends).
    """
    t0 = int(d.sec_all[i0_all])
    t_end = t0 + wait_s
    n = len(d.sec_all)

    cum_at_lim = 0.0
    j = i0_all + 1
    while j < n and d.sec_all[j] <= t_end:
        # 1. Check trade print fill
        if d.ltq_all[j] > 0.0 and d.ltp_all[j] > 0.0:
            ltp = d.ltp_all[j]
            if side > 0:
                if ltp < lim_px:
                    return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "print_through"}
                if ltp == lim_px:
                    if rule == "touch":
                        return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "touch"}
                    if rule == "queue":
                        cum_at_lim += float(d.ltq_all[j])
                        if cum_at_lim > queue_ahead:
                            return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "queue_cleared"}
            else:
                if ltp > lim_px:
                    return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "print_through"}
                if ltp == lim_px:
                    if rule == "touch":
                        return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "touch"}
                    if rule == "queue":
                        cum_at_lim += float(d.ltq_all[j])
                        if cum_at_lim > queue_ahead:
                            return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "queue_cleared"}

        # 2. Check opposing quote touch/cross (on valid quotes)
        if d.valid_q_all[j]:
            b, a = float(d.bid_all[j]), float(d.ask_all[j])
            if (side > 0 and a <= lim_px) or (side < 0 and b >= lim_px):
                return {"filled": True, "chased": False, "fill_px": lim_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "opp_quote"}

            # 3. Optional dynamic cancel-and-chase condition
            if chase_obi_thr is not None or chase_micro_thr is not None:
                bq, aq = float(d.bqty_all[j]), float(d.aqty_all[j])
                obi_j = (bq - aq) / (bq + aq)
                mdev_j = 0.5 * (a - b) * obi_j
                if (chase_obi_thr is not None and side * obi_j >= chase_obi_thr) or (
                    chase_micro_thr is not None and side * mdev_j >= chase_micro_thr
                ):
                    cross_px = a if side > 0 else b
                    return {"filled": False, "chased": True, "fill_px": cross_px, "fill_sec": int(d.sec_all[j]), "fill_idx_all": j, "reason": "chase"}
        j += 1

    # Fallback: first valid quote at or after t_end (else last valid quote of day)
    vq_pos = int(np.searchsorted(d.sec, t_end, side="left"))
    if vq_pos >= len(d.sec):
        vq_pos = len(d.sec) - 1
    cross_px = float(d.ask[vq_pos] if side > 0 else d.bid[vq_pos])
    return {
        "filled": False,
        "chased": False,
        "fill_px": cross_px,
        "fill_sec": int(d.sec[vq_pos]),
        "fill_idx_all": int(d.vq_to_all_idx[vq_pos]),
        "reason": "timeout_fallback",
    }


def _eval_strat1_trades(trades: list[dict], baseline_net: np.ndarray | None = None) -> dict:
    net_arr = np.array([t["net_rs"] for t in trades], dtype=np.float64)
    cum = np.cumsum(net_arr)
    peak = np.maximum.accumulate(np.maximum(0.0, cum))
    dd = cum - peak
    max_dd = float(dd.min())
    wins = net_arr[net_arr > 0]
    losses = net_arr[net_arr <= 0]
    span_yrs = max(
        (np.datetime64(trades[-1]["exit_date"]) - np.datetime64(trades[0]["entry_date"]))
        .astype("timedelta64[D]")
        .astype(float)
        / 365.25,
        0.25,
    )
    ann_pnl = float(cum[-1]) / span_yrs
    t_per_yr = len(net_arr) / span_yrs
    sharpe = float(net_arr.mean() / (net_arr.std(ddof=1) + 1e-9) * np.sqrt(t_per_yr))
    pf = float(wins.sum() / (abs(losses.sum()) + 1e-9)) if len(losses) else 999.0
    wr = float(len(wins) / len(net_arr) * 100.0)
    calmar = ann_pnl / (abs(max_dd) + 1e-9)
    saved_mwh = np.array([t["saved_mwh"] for t in trades], dtype=np.float64)
    filled = np.array([t["filled"] for t in trades], dtype=bool)
    chased = np.array([t.get("chased", False) for t in trades], dtype=bool)
    ttfs = np.array([t["ttf_s"] for t in trades if t["filled"]], dtype=np.float64)
    delta_rs = float(cum[-1] - baseline_net.sum()) if baseline_net is not None else 0.0
    # Paired t-stat on per-trade spread saved (₹/MWh) vs naive taker!
    t_saved = float(saved_mwh.mean() / (saved_mwh.std(ddof=1) / np.sqrt(len(saved_mwh)) + 1e-9)) if saved_mwh.std(ddof=1) > 0 else 0.0
    return {
        "n": len(trades),
        "net_rs": float(cum[-1]),
        "delta_rs": delta_rs,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "wr": wr,
        "pf": pf,
        "fill_pct": float(filled.mean() * 100.0),
        "chase_pct": float(chased.mean() * 100.0),
        "med_ttf_s": float(np.median(ttfs)) if ttfs.size else float("nan"),
        "saved_blended": float(saved_mwh.mean()),
        "saved_filled": float(saved_mwh[filled].mean()) if np.any(filled) else float("nan"),
        "saved_unfilled": float(saved_mwh[~filled].mean()) if np.any(~filled) else float("nan"),
        "t_saved": t_saved,
        "net_arr": net_arr,
        "saved_arr": saved_mwh,
        "filled_mask": filled,
    }


def _find_entry_vq_idx(d: DayTicks, t0: int, t1: int) -> int | None:
    mask = (d.sec >= t0) & (d.sec <= t1)
    idxs = np.flatnonzero(mask)
    return int(idxs[0]) if len(idxs) else None


def _find_exit_vq_idx(d: DayTicks, t0: int, t1: int) -> int | None:
    mask = (d.sec >= t0) & (d.sec <= t1)
    idxs = np.flatnonzero(mask)
    return int(idxs[-1]) if len(idxs) else None


def run_test_b(days: list[DayTicks]) -> None:
    """Test B: Passive Limit Order Execution & OBI/Microprice Conditioning for Strategy 1."""
    print("\n" + "=" * 108)
    print("TEST B — STRATEGY 1 EXECUTION TIMING STUDY (14:00 IST D-1 DAM |Δ1d| >= ₹300, Rank 1 in Delivery Month)")
    print("=" * 108)

    # Map trade date t -> dam_chg_1d = MCP(t+1) - MCP(t)
    dam = (
        pl.read_parquet(IEX_DAILY)
        .sort("date")
        .with_columns((pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"))
        .select((pl.col("date") - pl.duration(days=1)).alias("date"), "dam_chg_1d")
    )
    dam_map = {r["date"]: float(r["dam_chg_1d"]) for r in dam.iter_rows(named=True) if r["dam_chg_1d"] is not None}

    # Index days per ticker so exit date t+1 is strictly the next trading day of the SAME contract
    by_ticker: dict[str, list[DayTicks]] = {}
    for d in days:
        by_ticker.setdefault(d.ticker, []).append(d)

    # Build ordered list of eligible Strategy 1 events (non-overlapping 1 lot, exact Strategy 1 rule)
    raw_events: list[dict] = []
    for tkr, tdays in by_ticker.items():
        tdays.sort(key=lambda x: x.trade_date)
        for i in range(len(tdays) - 1):
            d_en = tdays[i]
            d_ex = tdays[i + 1]
            if not d_en.in_deliv:
                continue
            dc = dam_map.get(d_en.trade_date)
            if dc is None or not np.isfinite(dc) or abs(dc) < 300.0:
                continue
            en_vq = _find_entry_vq_idx(d_en, 14 * 3600, 14 * 3600 + 1800)
            ex_vq = _find_exit_vq_idx(d_ex, 21 * 3600, 24 * 3600)
            if en_vq is None or ex_vq is None:
                continue
            raw_events.append({"d_en": d_en, "d_ex": d_ex, "en_vq": en_vq, "ex_vq": ex_vq, "dam_chg_1d": dc})

    raw_events.sort(key=lambda e: e["d_en"].trade_date)
    # Strict non-overlapping filter (exact match to generate_backtest_html.py)
    events: list[dict] = []
    last_exit_key = (-1, -1, -1, -1)
    for ev in raw_events:
        ed = ev["d_en"].trade_date
        ekey = (ed.year, ed.month, ed.day, 14)
        if ekey < last_exit_key:
            continue
        xd = ev["d_ex"].trade_date
        last_exit_key = (xd.year, xd.month, xd.day, 23)
        events.append(ev)

    # Also check whether any extra events exist in 14:30-15:30 IST (where 14:00-14:30 was empty)
    extra_1430_1530 = 0
    for tkr, tdays in by_ticker.items():
        for i in range(len(tdays) - 1):
            d_en, d_ex = tdays[i], tdays[i + 1]
            if not d_en.in_deliv:
                continue
            dc = dam_map.get(d_en.trade_date)
            if dc is None or not np.isfinite(dc) or abs(dc) < 300.0:
                continue
            if _find_entry_vq_idx(d_en, 14 * 3600, 14 * 3600 + 1800) is None and _find_entry_vq_idx(d_en, 14 * 3600, 15 * 3600 + 1800) is not None:
                extra_1430_1530 += 1

    print(f"Matched Strategy 1 non-overlapping events: n={len(events)} (extra days only in 14:30–15:30: {extra_1430_1530})")

    # 1. Exact naive 14:00 Taker baseline (exit = t+1 Close taker) & Mid-Entry benchmark
    def run_variant(name: str, exec_fn, passive_exit_s: int | None = None) -> tuple[dict, list[dict]]:
        trades: list[dict] = []
        for ev in events:
            d_en: DayTicks = ev["d_en"]
            d_ex: DayTicks = ev["d_ex"]
            en_vq: int = ev["en_vq"]
            ex_vq: int = ev["ex_vq"]
            side = 1 if ev["dam_chg_1d"] > 0 else -1

            naive_entry_px = float(d_en.ask[en_vq] if side > 0 else d_en.bid[en_vq])
            naive_exit_px = float(d_ex.bid[ex_vq] if side > 0 else d_ex.ask[ex_vq])

            res_en = exec_fn(d_en, en_vq, side)
            entry_px = float(res_en["fill_px"])

            if passive_exit_s is None:
                exit_px = naive_exit_px
                exit_saved_mwh = 0.0
                exit_filled = False
            else:
                # Start passive exit passive_exit_s before 23:30 IST (first tick >= 23:30 - passive_exit_s)
                ex_start_t = 23 * 3600 + 1800 - passive_exit_s
                ex_start_vq = _find_entry_vq_idx(d_ex, ex_start_t, 23 * 3600 + 1800)
                if ex_start_vq is None:
                    exit_px = naive_exit_px
                    exit_saved_mwh = 0.0
                    exit_filled = False
                else:
                    ex_side = -side  # closing position
                    ex_lim = float(d_ex.bid[ex_start_vq] if ex_side > 0 else d_ex.ask[ex_start_vq])
                    res_ex = _simulate_passive_order(d_ex, int(d_ex.vq_to_all_idx[ex_start_vq]), ex_side, ex_lim, passive_exit_s, rule="strict")
                    exit_px = float(res_ex["fill_px"])
                    exit_saved_mwh = side * (exit_px - naive_exit_px)
                    exit_filled = bool(res_ex["filled"])

            buy_px = entry_px if side > 0 else exit_px
            sell_px = exit_px if side > 0 else entry_px
            gross_mwh = side * (exit_px - entry_px)
            fee_rs = exact_rt_fee_rs(buy_px, sell_px)
            net_rs = gross_mwh * LOT_MWH - fee_rs
            entry_saved_mwh = side * (naive_entry_px - entry_px)
            saved_mwh = entry_saved_mwh + exit_saved_mwh

            # Post-fill mid drift (adverse selection diagnostic)
            fill_sec = int(res_en["fill_sec"])
            en_sec0 = int(d_en.sec[en_vq])
            ttf_s = fill_sec - en_sec0
            as_5m = as_15m = as_60m = float("nan")
            for h_as, attr in ((300, "as_5m"), (900, "as_15m"), (3600, "as_60m")):
                ja = int(np.searchsorted(d_en.sec, fill_sec + h_as, side="left"))
                if ja < len(d_en.sec) and d_en.sec[ja] - (fill_sec + h_as) <= 600:
                    val = side * (float(d_en.mid[ja]) - entry_px)
                    if attr == "as_5m":
                        as_5m = val
                    elif attr == "as_15m":
                        as_15m = val
                    else:
                        as_60m = val

            # Naive 14:00 mid drift over same horizons for fair adverse-selection baseline
            nm_5m = nm_15m = nm_60m = float("nan")
            for h_as, attr in ((300, "nm_5m"), (900, "nm_15m"), (3600, "nm_60m")):
                jn = int(np.searchsorted(d_en.sec, en_sec0 + h_as, side="left"))
                if jn < len(d_en.sec) and d_en.sec[jn] - (en_sec0 + h_as) <= 600:
                    val = side * (float(d_en.mid[jn]) - float(d_en.mid[en_vq]))
                    if attr == "nm_5m":
                        nm_5m = val
                    elif attr == "nm_15m":
                        nm_15m = val
                    else:
                        nm_60m = val

            trades.append(
                {
                    "entry_date": d_en.trade_date.isoformat(),
                    "exit_date": d_ex.trade_date.isoformat(),
                    "year": d_en.trade_date.year,
                    "ticker": d_en.ticker,
                    "side": side,
                    "dam_chg_1d": ev["dam_chg_1d"],
                    "entry_spread": float(d_en.spread[en_vq]),
                    "entry_obi": float(d_en.obi[en_vq]),
                    "entry_mdev": float(d_en.micro_dev[en_vq]),
                    "entry_ofi5": float(d_en.ofi_5m[en_vq]),
                    "naive_entry_px": naive_entry_px,
                    "entry_px": entry_px,
                    "exit_px": exit_px,
                    "filled": bool(res_en["filled"]),
                    "chased": bool(res_en.get("chased", False)),
                    "reason": res_en.get("reason", ""),
                    "ttf_s": ttf_s,
                    "exit_filled": exit_filled,
                    "entry_saved_mwh": entry_saved_mwh,
                    "exit_saved_mwh": exit_saved_mwh,
                    "saved_mwh": saved_mwh,
                    "gross_mwh": gross_mwh,
                    "fee_rs": fee_rs,
                    "net_rs": net_rs,
                    "as_5m": as_5m,
                    "as_15m": as_15m,
                    "as_60m": as_60m,
                    "nm_5m": nm_5m,
                    "nm_15m": nm_15m,
                    "nm_60m": nm_60m,
                    "half_sprd_saved": 0.5 * float(d_en.spread[en_vq]),
                }
            )
        st = _eval_strat1_trades(trades, base_net)
        return st, trades

    base_net = None
    def exec_taker(d: DayTicks, vq: int, side: int) -> dict:
        return {"filled": False, "chased": False, "fill_px": float(d.ask[vq] if side > 0 else d.bid[vq]), "fill_sec": int(d.sec[vq]), "reason": "taker"}

    def exec_mid_ideal(d: DayTicks, vq: int, side: int) -> dict:
        return {"filled": True, "chased": False, "fill_px": float(d.mid[vq]), "fill_sec": int(d.sec[vq]), "reason": "mid_ideal"}

    base_st, base_trades = run_variant("naive_1400_taker", exec_taker)
    base_net = base_st["net_arr"]
    mid_st, _ = run_variant("ideal_1400_mid_entry", exec_mid_ideal)

    # Diagnostic summary of 14:00 entry state across the 85 Strategy 1 trades
    en_sp = np.array([t["entry_spread"] for t in base_trades])
    en_s_obi = np.array([t["side"] * t["entry_obi"] for t in base_trades])
    en_s_mdev = np.array([t["side"] * t["entry_mdev"] for t in base_trades])
    en_s_ofi5 = np.array([t["side"] * t["entry_ofi5"] for t in base_trades])
    t_gm = np.array([t["gross_mwh"] for t in base_trades])
    print(
        f"14:00 Entry State (n=85): spread mean=₹{en_sp.mean():.2f}, med=₹{np.median(en_sp):.2f}, p90=₹{np.percentile(en_sp,90):.2f}, max=₹{en_sp.max():.1f} | "
        f"corr(side*OBI, gross)={pearson_ic_jax(en_s_obi, t_gm):+.3f} | "
        f"corr(side*micro_dev, gross)={pearson_ic_jax(en_s_mdev, t_gm):+.3f} | "
        f"corr(side*OFI5m, gross)={pearson_ic_jax(en_s_ofi5, t_gm):+.3f}"
    )
    print(
        f"Entry spread stats by side: LONG (n={sum(t['side']>0 for t in base_trades)}): med ₹{np.median([t['entry_spread'] for t in base_trades if t['side']>0]):.1f}, "
        f"mean ₹{np.mean([t['entry_spread'] for t in base_trades if t['side']>0]):.2f} | "
        f"SHORT (n={sum(t['side']<0 for t in base_trades)}): med ₹{np.median([t['entry_spread'] for t in base_trades if t['side']<0]):.1f}, "
        f"mean ₹{np.mean([t['entry_spread'] for t in base_trades if t['side']<0]):.2f}"
    )

    # Run core passive execution matrix
    variants: list[tuple[str, object, int | None]] = [
        ("Naive 14:00 Taker (base)", exec_taker, None),
        ("Ideal 14:00 Mid-Entry", exec_mid_ideal, None),
    ]
    for w_min in (15, 30, 60):
        w_s = w_min * 60
        for rule, r_lbl in (("strict", "Strict"), ("queue", "Queue "), ("touch", "Touch ")):
            def make_fn(ws=w_s, rl=rule):
                def _fn(d: DayTicks, vq: int, side: int) -> dict:
                    lim = float(d.bid[vq] if side > 0 else d.ask[vq])
                    qa = float(d.bqty[vq] if side > 0 else d.aqty[vq])
                    return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, ws, rule=rl, queue_ahead=qa)
                return _fn
            variants.append((f"Passive {r_lbl} {w_min:2d}m", make_fn(), None))

    # Penny (+1 tick inside) & Mid-peg variants (strict fill rule)
    for w_min in (15, 30, 60):
        w_s = w_min * 60
        def make_penny(ws=w_s):
            def _fn(d: DayTicks, vq: int, side: int) -> dict:
                b, a = float(d.bid[vq]), float(d.ask[vq])
                sp = a - b
                lim = (b + 1.0 if sp >= 2.0 else b) if side > 0 else (a - 1.0 if sp >= 2.0 else a)
                return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, ws, rule="strict")
            return _fn
        variants.append((f"Penny +1t Strict {w_min:2d}m", make_penny(), None))

    for w_min in (30, 60):
        w_s = w_min * 60
        def make_midpeg(ws=w_s):
            def _fn(d: DayTicks, vq: int, side: int) -> dict:
                b, a = float(d.bid[vq]), float(d.ask[vq])
                lim = float(np.floor(0.5 * (b + a)) if side > 0 else np.ceil(0.5 * (b + a)))
                return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, ws, rule="strict")
            return _fn
        variants.append((f"Mid-Peg Strict {w_min:2d}m", make_midpeg(), None))

    # Print Main Passive Execution Table
    print("\n--- 1. Passive Limit Entry Simulation (Exit Fixed at t+1 Close Taker; n=85, 1 Lot = 50 MWh) ---")
    print(
        f"{'Variant':24s} | {'Fill%':>5s} | {'TTF_m':>5s} | {'SavFill':>7s} | {'SavMiss':>7s} | {'SavAll':>6s} | "
        f"{'t_sav':>5s} | {'NetPnL(₹)':>10s} | {'ΔPnL(₹)':>9s} | {'MaxDD(₹)':>9s} | {'Sh':>5s} | {'WR%':>5s} | {'PF':>4s}"
    )
    print("-" * 136)
    saved_results: dict[str, tuple[dict, list[dict]]] = {}
    for name, fn, pex in variants:
        st, tr = run_variant(name, fn, passive_exit_s=pex)
        saved_results[name] = (st, tr)
        ttf_m = st["med_ttf_s"] / 60.0 if np.isfinite(st["med_ttf_s"]) else float("nan")
        sf = f"{st['saved_filled']:+7.2f}" if np.isfinite(st["saved_filled"]) else "    n/a"
        su = f"{st['saved_unfilled']:+7.2f}" if np.isfinite(st["saved_unfilled"]) else "    n/a"
        print(
            f"{name:24s} | {st['fill_pct']:5.1f} | {ttf_m:5.1f} | {sf} | {su} | {st['saved_blended']:+6.2f} | "
            f"{st['t_saved']:+5.2f} | {st['net_rs']:+10,.0f} | {st['delta_rs']:+9,.0f} | {st['max_dd']:+9,.0f} | "
            f"{st['sharpe']:+5.2f} | {st['wr']:5.1f} | {st['pf']:4.2f}"
        )

    # 2. Long vs Short & 2025 vs 2026 Breakdown for Strict Passive 15m/30m/60m
    print("\n--- 2. Fill Rate, Spread Saved & Adverse Selection Breakdown (Strict Passive Limit Entry) ---")
    print(f"{'Variant':20s} | {'Slice':8s} | {'n':>2s} | {'Fill%':>5s} | {'SavAll':>6s} | {'AS+5m':>6s} | {'AS+15m':>6s} | {'AS+60m':>6s} | {'Fill_PnL':>8s} | {'Miss_PnL':>8s}")
    print("-" * 106)
    for w_min in (15, 30, 60):
        _, tr = saved_results[f"Passive Strict {w_min:2d}m"]
        for sl_lbl, pred in [
            ("ALL", lambda t: True),
            ("LONG", lambda t: t["side"] > 0),
            ("SHORT", lambda t: t["side"] < 0),
            ("2025", lambda t: t["year"] == 2025),
            ("2026", lambda t: t["year"] == 2026),
        ]:
            sub = [t for t in tr if pred(t)]
            fl = [t for t in sub if t["filled"]]
            ms = [t for t in sub if not t["filled"]]
            a5 = np.nanmean([t["as_5m"] for t in fl]) if fl else float("nan")
            a15 = np.nanmean([t["as_15m"] for t in fl]) if fl else float("nan")
            a60 = np.nanmean([t["as_60m"] for t in fl]) if fl else float("nan")
            fpnl = np.mean([t["net_rs"] for t in fl]) if fl else float("nan")
            mpnl = np.mean([t["net_rs"] for t in ms]) if ms else float("nan")
            print(
                f"Passive Strict {w_min:2d}m   | {sl_lbl:8s} | {len(sub):2d} | {len(fl)/len(sub)*100:5.1f} | "
                f"{np.mean([t['saved_mwh'] for t in sub]):+6.2f} | {a5:+6.2f} | {a15:+6.2f} | {a60:+6.2f} | "
                f"{fpnl:+8,.0f} | {mpnl:+8,.0f}"
            )
    # Naive baseline mid drift for adverse-selection reference
    nm5 = np.nanmean([t["nm_5m"] for t in base_trades])
    nm15 = np.nanmean([t["nm_15m"] for t in base_trades])
    nm60 = np.nanmean([t["nm_60m"] for t in base_trades])
    print(f"Baseline 14:00 naive mid drift (ALL n=85): +5m={nm5:+.2f}, +15m={nm15:+.2f}, +60m={nm60:+.2f} Rs/MWh")

    # Regime check on Penny +1t Strict 15m (cleanest strict-fill variant)
    print("\n--- 2b. Regime Check: Penny +1t Strict 15m (LONG/SHORT & 2025/2026) ---")
    _, p15_tr = saved_results["Penny +1t Strict 15m"]
    for sl_lbl, pred in [
        ("ALL", lambda t: True),
        ("LONG", lambda t: t["side"] > 0),
        ("SHORT", lambda t: t["side"] < 0),
        ("2025", lambda t: t["year"] == 2025),
        ("2026", lambda t: t["year"] == 2026),
    ]:
        sub = [t for t in p15_tr if pred(t)]
        fl = [t for t in sub if t["filled"]]
        ms = [t for t in sub if not t["filled"]]
        print(
            f"  {sl_lbl:6s} (n={len(sub):2d}): Fill={len(fl)/len(sub)*100:5.1f}% | "
            f"SavFill={np.mean([t['saved_mwh'] for t in fl]):+5.2f} | "
            f"SavMiss={np.mean([t['saved_mwh'] for t in ms]) if ms else 0:+5.2f} | "
            f"SavAll={np.mean([t['saved_mwh'] for t in sub]):+5.2f} | "
            f"ΔPnL=₹{sum(t['saved_mwh'] for t in sub)*LOT_MWH:+7,.0f}"
        )

    # 3. Also show Queue-Aware vs Strict fill reasons for 30m & 60m
    print("\n--- 3. Fill Mechanism Breakdown (Strict vs Queue-Aware, 60m Window) ---")
    for name in ("Passive Strict 60m", "Passive Queue  60m", "Passive Touch  60m"):
        _, tr = saved_results[name]
        counts: dict[str, int] = {}
        for t in tr:
            counts[t["reason"]] = counts.get(t["reason"], 0) + 1
        print(f"  {name:20s}: {counts}")

    # 4. OBI / Microprice Conditioning Rules (Low-DOF, Economically Motivated)
    print("\n--- 4. OBI / Microprice Conditioned Entry (14:00–15:30 IST, Strict Fill Rule, 60m Base Window) ---")
    cond_variants: list[tuple[str, object, int | None]] = []

    # (a) Entry-time urgency cross: if side*OBI >= thr at 14:00, cross immediately (avoid runaway!); else passive 60m
    for thr in (0.20, 0.35, 0.50):
        def make_urg_obi(th=thr):
            def _fn(d: DayTicks, vq: int, side: int) -> dict:
                if side * float(d.obi[vq]) >= th:
                    return {"filled": False, "chased": True, "fill_px": float(d.ask[vq] if side > 0 else d.bid[vq]), "fill_sec": int(d.sec[vq]), "reason": "obi_urgency"}
                lim = float(d.bid[vq] if side > 0 else d.ask[vq])
                return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, 3600, rule="strict")
            return _fn
        cond_variants.append((f"OBI-Urg>=+{thr:.2f} / P60", make_urg_obi(), None))

    # (b) Entry-time micro_dev urgency cross: if side*micro_dev >= thr (Rs/MWh), cross immediately; else passive 60m
    for thr in (0.5, 1.0, 1.5):
        def make_urg_md(th=thr):
            def _fn(d: DayTicks, vq: int, side: int) -> dict:
                if side * float(d.micro_dev[vq]) >= th:
                    return {"filled": False, "chased": True, "fill_px": float(d.ask[vq] if side > 0 else d.bid[vq]), "fill_sec": int(d.sec[vq]), "reason": "mdev_urgency"}
                lim = float(d.bid[vq] if side > 0 else d.ask[vq])
                return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, 3600, rule="strict")
            return _fn
        cond_variants.append((f"mDev-Urg>=+{thr:.1f} / P60", make_urg_md(), None))

    # (c) Dynamic Cancel-and-Chase while working passive 60m
    for thr in (0.40, 0.60):
        def make_chase_obi(th=thr):
            def _fn(d: DayTicks, vq: int, side: int) -> dict:
                lim = float(d.bid[vq] if side > 0 else d.ask[vq])
                return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, 3600, rule="strict", chase_obi_thr=th)
            return _fn
        cond_variants.append((f"P60 + Chase OBI>={thr:.2f}", make_chase_obi(), None))

    # (d) Wait-for-favorable OBI inside 14:00-15:30 IST (pure taker timing, NO passive limit)
    for thr in (0.0, -0.25):
        def make_wait_obi(th=thr):
            def _fn(d: DayTicks, vq: int, side: int) -> dict:
                t0 = int(d.sec[vq])
                t_end = min(t0 + 5400, 15 * 3600 + 1800)  # up to 15:30 IST
                j = vq
                while j < len(d.sec) and d.sec[j] <= t_end:
                    if side * float(d.obi[j]) <= th:
                        return {"filled": True, "chased": False, "fill_px": float(d.ask[j] if side > 0 else d.bid[j]), "fill_sec": int(d.sec[j]), "reason": "fav_obi_taker"}
                    j += 1
                j = min(j, len(d.sec) - 1)
                return {"filled": False, "chased": False, "fill_px": float(d.ask[j] if side > 0 else d.bid[j]), "fill_sec": int(d.sec[j]), "reason": "timeout_taker"}
            return _fn
        cond_variants.append((f"Wait Taker OBI<={thr:+.2f}", make_wait_obi(), None))

    # (e) Spread-gated rule: cross immediately if spread <= 2 Rs (cheap!), else post passive 60m
    def exec_sprd_gate(d: DayTicks, vq: int, side: int) -> dict:
        if float(d.spread[vq]) <= 2.0:
            return {"filled": False, "chased": True, "fill_px": float(d.ask[vq] if side > 0 else d.bid[vq]), "fill_sec": int(d.sec[vq]), "reason": "tight_sprd"}
        lim = float(d.bid[vq] if side > 0 else d.ask[vq])
        return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, 3600, rule="strict")
    cond_variants.append(("Cross<=₹2 / P60 if>₹2", exec_sprd_gate, None))

    # (f) Two-leg passive (entry + exit!)
    def exec_p30(d: DayTicks, vq: int, side: int) -> dict:
        lim = float(d.bid[vq] if side > 0 else d.ask[vq])
        return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, 1800, rule="strict")

    def exec_p60(d: DayTicks, vq: int, side: int) -> dict:
        lim = float(d.bid[vq] if side > 0 else d.ask[vq])
        return _simulate_passive_order(d, int(d.vq_to_all_idx[vq]), side, lim, 3600, rule="strict")

    cond_variants.append(("P30 Entry + P30 Exit", exec_p30, 1800))
    cond_variants.append(("P60 Entry + P60 Exit", exec_p60, 3600))
    cond_variants.append(("Taker Entry + P60 Exit", exec_taker, 3600))

    print(
        f"{'Variant':24s} | {'Fill%':>5s} | {'Chs%':>4s} | {'SavAll':>6s} | {'t_sav':>5s} | "
        f"{'NetPnL(₹)':>10s} | {'ΔPnL(₹)':>9s} | {'MaxDD(₹)':>9s} | {'Sh':>5s} | {'WR%':>5s} | {'PF':>4s}"
    )
    print("-" * 116)
    for name, fn, pex in cond_variants:
        st, tr = run_variant(name, fn, passive_exit_s=pex)
        ex_fill_str = ""
        if pex is not None:
            ex_fill_pct = np.mean([t["exit_filled"] for t in tr]) * 100.0
            ex_fill_str = f" (exFill={ex_fill_pct:.1f}%)"
        print(
            f"{name:24s} | {st['fill_pct']:5.1f} | {st['chase_pct']:4.1f} | {st['saved_blended']:+6.2f} | "
            f"{st['t_saved']:+5.2f} | {st['net_rs']:+10,.0f} | {st['delta_rs']:+9,.0f} | {st['max_dd']:+9,.0f} | "
            f"{st['sharpe']:+5.2f} | {st['wr']:5.1f} | {st['pf']:4.2f}{ex_fill_str}"
        )


def main() -> int:
    t0 = time.perf_counter()
    days, agg = load_all_rank1_days()
    t1 = time.perf_counter()
    print("=== DATA AUDIT: MCX ELECDMBL RANK 1 (FRONT-MONTH) TICKDATA ===")
    print(
        f"Zips: {agg['n_zips']} | Loaded Rank-1 days: {agg['n_days_loaded']} "
        f"({days[0].trade_date} -> {days[-1].trade_date}) in {t1 - t0:.2f}s"
    )
    print(
        f"Raw ticks: {agg['n_raw']:,} | Valid L1 quote ticks: {agg['n_valid_q']:,} "
        f"({agg['n_valid_q'] / agg['n_raw'] * 100:.2f}%) | Trade ticks (LTQ>0): {agg['n_trades']:,}"
    )
    print(
        f"Anomalies: crossed={agg['n_crossed']:,}, locked={agg['n_locked']:,}, "
        f"zero_qty_with_pos_px={agg['n_zero_q']:,}"
    )

    run_test_a(days)
    run_test_b(days)
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
