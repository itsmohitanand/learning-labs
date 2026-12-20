#!/usr/bin/env python3
"""Rigorous Stress-Testing, New Candidate Strategies (4 & 5), and Multi-Strategy Portfolio (6)
on MCX Electricity Futures (ELECDMBL).

STRICT RULES:
- Polars + NumPy + JAX only (NO pandas).
- Strictly zero look-ahead, real L1 Bid/Ask fills from all 373 TickData/ zips.
- Exact MCX RT fee formula at each trade's actual price (1 lot = 50 MWh).
- Does NOT modify any existing scripts, data files, or access external networks.

Outputs:
- reports/robustness_and_portfolio.md
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
TICK_DIR = ROOT / "TickData"
IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
OUT_MD = ROOT / "reports" / "robustness_and_portfolio.md"

LOT_MWH = 50.0
COMP_START_YM = "2025-08"
COMP_END_YM = "2026-11"

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
DOW_NAMES = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}


def parse_expiry(tkr: str) -> dt.date:
    s = tkr.replace("ELECDMBL", "").split("FUT")[0]
    return dt.date(2000 + int(s[5:7]), MONTH_MAP[s[2:5].upper()], int(s[:2]))


def exact_rt_fee_rs(buy_px: float, sell_px: float) -> float:
    buy_n = buy_px * LOT_MWH
    sell_n = sell_px * LOT_MWH
    tot_n = buy_n + sell_n
    brok = 40.0  # Rs 20 buy + Rs 20 sell
    mcx = tot_n * 2.10e-5
    sebi = tot_n * 1.0e-6
    gst = 0.18 * (brok + mcx + sebi)
    ctt = sell_n * 1.0e-4
    stamp = buy_n * 2.0e-5
    return brok + mcx + sebi + gst + ctt + stamp


def exact_leg_fees_rs(entry_px: float, exit_px: float, side: int) -> tuple[float, float]:
    """Split exact MCX RT fee into entry leg and exit leg (sums identically to exact_rt_fee_rs)."""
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
    e_tax = entry_n * 2.0e-5 if side > 0 else entry_n * 1.0e-4
    x_tax = exit_n * 1.0e-4 if side > 0 else exit_n * 2.0e-5
    entry_fee = e_brok + e_mcx + e_sebi + e_gst + e_tax
    exit_fee = x_brok + x_mcx + x_sebi + x_gst + x_tax
    buy_px = entry_px if side > 0 else exit_px
    sell_px = exit_px if side > 0 else entry_px
    assert abs((entry_fee + exit_fee) - exact_rt_fee_rs(buy_px, sell_px)) < 1e-6
    return entry_fee, exit_fee


def load_full_intraday_panel() -> pl.DataFrame:
    """Single-pass extraction of Rank 1 & Rank 2 L1 Bid/Ask snapshots from all 373 TickData zips."""
    rows: list[dict] = []
    snap_specs = [
        ("open",  9 * 3600 + 300,  10 * 3600 + 1800, True),
        ("t1330", 13 * 3600 + 1800, 14 * 3600,       True),
        ("t1400", 14 * 3600,        14 * 3600 + 1800, True),
        ("t1430", 14 * 3600 + 1800, 15 * 3600,       True),
        ("t1500", 15 * 3600,        15 * 3600 + 1800, True),
        ("t1530", 15 * 3600 + 1800, 16 * 3600,       True),
        ("t1600", 16 * 3600,        16 * 3600 + 1800, True),
        ("t1800", 18 * 3600,        18 * 3600 + 1800, True),
        ("close", 21 * 3600,        23 * 3600 + 3600, False),
        ("noon",  11 * 3600,        12 * 3600 + 300,  False),  # expiry-day noon close
    ]
    zips = sorted(TICK_DIR.rglob("*.zip"))
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            dated = sorted(
                (parse_expiry(Path(n).name.replace(".csv", "")), n, Path(n).name.replace(".csv", ""))
                for n in names
            )
            for rank, (exp, fn, tkr) in enumerate(dated[:2], start=1):
                raw = zf.read(fn)
                if not raw:
                    continue
                df = (
                    pl.read_csv(
                        io.BytesIO(raw),
                        schema_overrides={
                            "Date": pl.String,
                            "Time": pl.String,
                            "BuyPrice": pl.Float64,
                            "SellPrice": pl.Float64,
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
                        (pl.col("SellPrice") - pl.col("BuyPrice")).alias("spread"),
                    )
                )
                if df.height < 15:
                    continue
                dd, mm, yyyy = df["Date"][0].split("/")
                tdate = dt.date(int(yyyy), int(mm), int(dd))

                sec_arr = df["sec"].to_numpy()
                bid_arr = df["BuyPrice"].to_numpy()
                ask_arr = df["SellPrice"].to_numpy()

                rec: dict = {
                    "date": tdate,
                    "yr": tdate.year,
                    "qtr": f"{tdate.year}-Q{(tdate.month - 1) // 3 + 1}",
                    "ym": f"{tdate.year:04d}-{tdate.month:02d}",
                    "dow": tdate.isoweekday(),
                    "rank": rank,
                    "ticker": tkr,
                    "expiry": exp,
                    "dte": (exp - tdate).days,
                    "in_deliv": (tdate.year, tdate.month) == (exp.year, exp.month),
                    "med_spread": float(df["spread"].median()),
                    "vol_lots": float(df["LTQ"].sum()),
                    "n_ticks": int(df.height),
                    "last_b": float(bid_arr[-1]),
                    "last_a": float(ask_arr[-1]),
                }
                for sname, t0, t1, first in snap_specs:
                    mask = (sec_arr >= t0) & (sec_arr <= t1)
                    idxs = np.flatnonzero(mask)
                    if len(idxs) == 0:
                        rec[f"{sname}_b"] = float("nan")
                        rec[f"{sname}_a"] = float("nan")
                    else:
                        i = idxs[0] if first else idxs[-1]
                        rec[f"{sname}_b"] = float(bid_arr[i])
                        rec[f"{sname}_a"] = float(ask_arr[i])
                rows.append(rec)

    panel = pl.DataFrame(rows).sort(["ticker", "date"])
    return panel.with_columns(
        (0.5 * (pl.col("open_b") + pl.col("open_a"))).alias("open_mid"),
        (0.5 * (pl.col("t1400_b") + pl.col("t1400_a"))).alias("t1400_mid"),
        (0.5 * (pl.col("close_b") + pl.col("close_a"))).alias("close_mid"),
        (0.5 * (pl.col("noon_b") + pl.col("noon_a"))).alias("noon_mid"),
    )


def enrich_rank1(panel: pl.DataFrame, dam_daily: pl.DataFrame) -> pl.DataFrame:
    dam = (
        dam_daily.sort("date")
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
            pl.col("mcp_rs_mwh").alias("next_dam_mcp"),
        )
        .select(
            (pl.col("date") - pl.duration(days=1)).alias("date"),
            "dam_chg_1d",
            "next_dam_mcp",
        )
    )
    # Also attach day t's own DAM (delivery t) for reference
    dam_same = dam_daily.select(
        pl.col("date"),
        pl.col("mcp_rs_mwh").alias("today_dam_mcp"),
    )
    r1 = (
        panel.filter(pl.col("rank") == 1)
        .join(dam, on="date", how="left")
        .join(dam_same, on="date", how="left")
        .sort(["ticker", "date"])
        .with_columns(
            (pl.col("close_mid").shift(1) - pl.col("close_mid").shift(2)).over("ticker").alias("ret_prev_day"),
            (pl.col("close_mid") - pl.col("close_mid").shift(1)).over("ticker").alias("ret_cc_t"),
            # Same-contract forward timestamps & quotes
            pl.col("date").shift(-1).over("ticker").alias("d_p1"),
            pl.col("date").shift(-2).over("ticker").alias("d_p2"),
            pl.col("date").shift(-3).over("ticker").alias("d_p3"),
            pl.col("open_b").shift(-1).over("ticker").alias("p1_open_b"),
            pl.col("open_a").shift(-1).over("ticker").alias("p1_open_a"),
            pl.col("t1400_b").shift(-1).over("ticker").alias("p1_t1400_b"),
            pl.col("t1400_a").shift(-1).over("ticker").alias("p1_t1400_a"),
            pl.col("close_b").shift(-1).over("ticker").alias("p1_close_b"),
            pl.col("close_a").shift(-1).over("ticker").alias("p1_close_a"),
            pl.col("close_b").shift(-2).over("ticker").alias("p2_close_b"),
            pl.col("close_a").shift(-2).over("ticker").alias("p2_close_a"),
            pl.col("close_b").shift(-3).over("ticker").alias("p3_close_b"),
            pl.col("close_a").shift(-3).over("ticker").alias("p3_close_a"),
            pl.col("close_mid").shift(-1).over("ticker").alias("p1_close_mid"),
            pl.col("open_mid").shift(-1).over("ticker").alias("p1_open_mid"),
            # Overnight gap from Close(t) -> Open(t+1) strictly same contract
            (pl.col("open_mid").shift(-1) - pl.col("close_mid")).over("ticker").alias("ovn_mid_chg"),
            (pl.col("open_b").shift(-1) - pl.col("close_a")).over("ticker").alias("ovn_long_gross_mwh"),
            (pl.col("close_b") - pl.col("open_a").shift(-1)).over("ticker").alias("ovn_short_gross_mwh"),
            (pl.col("date").shift(-1) - pl.col("date")).over("ticker").dt.total_days().alias("gap_days"),
            (pl.col("dow").shift(-1)).over("ticker").alias("nxt_dow"),
        )
    )
    return r1


def simulate_s1(
    df: pl.DataFrame,
    sig_col: str,
    eb_col: str,
    ea_col: str,
    xb_col: str,
    xa_col: str,
    exit_date_col: str,
    entry_hour: int,
    exit_hour: int,
    mode: str = "taker",
    extra_slip_per_leg: float = 0.0,
) -> list[dict]:
    """Strictly 1-lot non-overlapping simulation with real L1 Bid/Ask fills and exact MCX fees."""
    sub = df.sort("date")
    trades: list[dict] = []
    last_exit_key = (-1, -1, -1, -1, -1)  # (y, m, d, hour, min)

    for row in sub.iter_rows(named=True):
        ed = row["date"]
        ekey = (ed.year, ed.month, ed.day, entry_hour // 100, entry_hour % 100)
        if ekey < last_exit_key:
            continue
        xd = row[exit_date_col]
        if xd is None:
            continue
        eb, ea = row[eb_col], row[ea_col]
        xb, xa = row[xb_col], row[xa_col]
        sig = row[sig_col]
        if sig is None or not all(np.isfinite([eb, ea, xb, xa, sig])) or sig == 0:
            continue

        side = 1 if sig > 0 else -1
        if mode == "taker":
            entry_px = (ea + extra_slip_per_leg) if side > 0 else (eb - extra_slip_per_leg)
            exit_px = (xb - extra_slip_per_leg) if side > 0 else (xa + extra_slip_per_leg)
        else:
            entry_px = 0.5 * (eb + ea) + side * extra_slip_per_leg
            exit_px = 0.5 * (xb + xa) - side * extra_slip_per_leg

        buy_px = entry_px if side > 0 else exit_px
        sell_px = exit_px if side > 0 else entry_px
        fee_rs = exact_rt_fee_rs(buy_px, sell_px)
        gross_mwh = side * (exit_px - entry_px)
        mid_mwh = side * (0.5 * (xb + xa) - 0.5 * (eb + ea))
        slip_and_sprd_rs = (mid_mwh - gross_mwh) * LOT_MWH
        gross_rs = gross_mwh * LOT_MWH
        net_rs = gross_rs - fee_rs

        last_exit_key = (xd.year, xd.month, xd.day, exit_hour // 100, exit_hour % 100)
        trades.append(
            {
                "entry_date": ed,
                "exit_date": xd,
                "ym": xd.strftime("%Y-%m"),
                "qtr": row["qtr"],
                "yr": row["yr"],
                "ticker": row["ticker"],
                "dte": int(row["dte"]),
                "side": side,
                "signal": float(sig),
                "entry_px": float(entry_px),
                "exit_px": float(exit_px),
                "mid_entry": float(0.5 * (eb + ea)),
                "mid_exit": float(0.5 * (xb + xa)),
                "mid_move_mwh": float(0.5 * (xb + xa) - 0.5 * (eb + ea)),
                "entry_sprd_mwh": float(ea - eb),
                "exit_sprd_mwh": float(xa - xb),
                "mid_gross_rs": float(mid_mwh * LOT_MWH),
                "gross_rs": float(gross_rs),
                "sprd_rs": float(slip_and_sprd_rs),
                "fee_rs": float(fee_rs),
                "net_rs": float(net_rs),
                "net_mwh": float(net_rs / LOT_MWH),
            }
        )
    return trades


def summarize_trades(trades: list[dict], span_override_yrs: float | None = None) -> dict:
    if len(trades) == 0:
        return {
            "n": 0, "net_rs": 0.0, "avg_rs": 0.0, "avg_mwh": 0.0, "gross_rs": 0.0,
            "sprd_rs": 0.0, "fee_rs": 0.0, "wr": 0.0, "pf": 0.0, "t_stat": 0.0,
            "sharpe": 0.0, "max_dd_rs": 0.0, "calmar": 0.0, "med_sprd_mwh": 0.0,
            "span_yrs": 0.0,
        }
    net = np.array([t["net_rs"] for t in trades], dtype=np.float64)
    gross = np.array([t["gross_rs"] for t in trades], dtype=np.float64)
    sprd = np.array([t["sprd_rs"] for t in trades], dtype=np.float64)
    fee = np.array([t["fee_rs"] for t in trades], dtype=np.float64)
    cum = np.cumsum(net)
    peak = np.maximum.accumulate(np.maximum(0.0, cum))
    dd = cum - peak
    max_dd = float(dd.min())
    wins = net[net > 0]
    losses = net[net <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else 999.0
    if span_override_yrs is not None:
        span_yrs = span_override_yrs
    else:
        span_days = max((trades[-1]["exit_date"] - trades[0]["entry_date"]).days, 1)
        span_yrs = max(span_days / 365.25, 0.25)
    t_per_yr = len(net) / span_yrs
    sd = float(net.std(ddof=1)) if len(net) > 1 else 0.0
    t_stat = float(net.mean() / (sd / np.sqrt(len(net)) + 1e-12)) if len(net) > 1 else 0.0
    sharpe = float(net.mean() / (sd + 1e-12) * np.sqrt(t_per_yr)) if len(net) > 1 else 0.0
    ann_pnl = float(cum[-1]) / span_yrs
    calmar = float(ann_pnl / abs(max_dd)) if max_dd < 0 else 999.0
    med_sprd = float(np.median([0.5 * (t["entry_sprd_mwh"] + t["exit_sprd_mwh"]) for t in trades]))
    return {
        "n": len(trades),
        "net_rs": float(cum[-1]),
        "avg_rs": float(net.mean()),
        "avg_mwh": float(net.mean() / LOT_MWH),
        "gross_rs": float(gross.sum()),
        "sprd_rs": float(sprd.sum()),
        "fee_rs": float(fee.sum()),
        "wr": float(len(wins) / len(net) * 100.0),
        "pf": pf,
        "t_stat": t_stat,
        "sharpe": sharpe,
        "max_dd_rs": max_dd,
        "calmar": calmar,
        "med_sprd_mwh": med_sprd,
        "span_yrs": span_yrs,
    }


def jax_perm_and_boot(trades: list[dict], n_trials: int = 10_000, seed: int = 2026) -> dict:
    """10,000-trial JAX sign-permutation tests & bootstrap CIs."""
    net = jnp.asarray([t["net_rs"] for t in trades], dtype=jnp.float64)
    mid_move = jnp.asarray([t["mid_move_mwh"] * LOT_MWH for t in trades], dtype=jnp.float64)
    cost = jnp.asarray([t["sprd_rs"] + t["fee_rs"] for t in trades], dtype=jnp.float64)
    n = net.shape[0]
    span_yrs = max((trades[-1]["exit_date"] - trades[0]["entry_date"]).days / 365.25, 0.25)
    t_per_yr = n / span_yrs

    obs_mean = float(jnp.mean(net))
    obs_tot = float(jnp.sum(net))

    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)

    # (a) Sign-flip on realized net PnL (H0: symmetric around 0)
    signs_a = jax.random.choice(k1, jnp.array([-1.0, 1.0]), shape=(n_trials, n))
    perm_net_means = jnp.mean(signs_a * net[None, :], axis=1)
    p_net_1s = float(jnp.mean(perm_net_means >= obs_mean))
    p_net_2s = float(jnp.mean(jnp.abs(perm_net_means) >= abs(obs_mean)))

    # (b) Randomize trade direction (+1/-1) on actual mid moves minus actual spread+fee cost
    # (H0: zero directional alpha; taker loses avg spread+fee!)
    signs_b = jax.random.choice(k2, jnp.array([-1.0, 1.0]), shape=(n_trials, n))
    rand_dir_means = jnp.mean(signs_b * mid_move[None, :] - cost[None, :], axis=1)
    p_dir_1s = float(jnp.mean(rand_dir_means >= obs_mean))
    rand_dir_null_mean = float(jnp.mean(rand_dir_means))

    # (c) Bootstrap CI (mean net ₹/trade, total net ₹, annualized trade-level Sharpe)
    idx = jax.random.randint(k3, shape=(n_trials, n), minval=0, maxval=n)
    samp = net[idx]
    b_mean = np.asarray(jnp.mean(samp, axis=1))
    b_sd = np.asarray(jnp.std(samp, axis=1, ddof=1))
    b_sh = np.where(b_sd > 1e-9, b_mean / b_sd * np.sqrt(t_per_yr), 0.0)
    b_tot = b_mean * n

    return {
        "n": int(n),
        "obs_mean_rs": obs_mean,
        "obs_tot_rs": obs_tot,
        "p_net_1s": p_net_1s,
        "p_net_2s": p_net_2s,
        "p_dir_1s": p_dir_1s,
        "null_dir_mean_rs": rand_dir_null_mean,
        "boot_mean_lo": float(np.percentile(b_mean, 2.5)),
        "boot_mean_hi": float(np.percentile(b_mean, 97.5)),
        "boot_tot_lo": float(np.percentile(b_tot, 2.5)),
        "boot_tot_hi": float(np.percentile(b_tot, 97.5)),
        "boot_sh_lo": float(np.percentile(b_sh, 2.5)),
        "boot_sh_med": float(np.percentile(b_sh, 50.0)),
        "boot_sh_hi": float(np.percentile(b_sh, 97.5)),
        "boot_prob_pos": float(np.mean(b_mean > 0.0) * 100.0),
    }


def build_causal_dow_cache(dam: pl.DataFrame, yms: list[str]) -> dict[str, dict[int, tuple[float, float]]]:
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


def run_strategy3_daily_mtm(
    dam_daily: pl.DataFrame,
    mcx_daily: pl.DataFrame,
    entry_day: int = 5,
    window: int = 14,
) -> tuple[dict[dt.date, float], list[dict], dict[dt.date, int]]:
    """Exact replica of Strategy 3 daily-MTM engine from generate_strategy3_html.py."""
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

    mcx = (
        mcx_daily.filter(pl.col("contract_rank") == 1)
        .with_columns(pl.col("expiry").dt.strftime("%Y-%m").alias("ym"))
        .filter(
            (pl.col("ym") >= COMP_START_YM)
            & (pl.col("ym") <= COMP_END_YM)
            & (pl.col("date").dt.strftime("%Y-%m") == pl.col("ym"))
        )
        .sort("date")
    )
    comp_yms = sorted(mcx["ym"].unique().to_list())
    dow_cache = build_causal_dow_cache(dam, comp_yms)

    daily_pnl: dict[dt.date, float] = {}
    daily_side: dict[dt.date, int] = {}
    trades: list[dict] = []

    for ym in comp_yms:
        rows = list(mcx.filter(pl.col("ym") == ym).sort("date").iter_rows(named=True))
        ddr = float(final_ddr[ym])
        entry_idx = next((i for i, r in enumerate(rows) if r["date"].day >= entry_day), None)
        if entry_idx is None:
            for r in rows:
                daily_pnl[r["date"]] = 0.0
                daily_side[r["date"]] = 0
            continue

        er = rows[entry_idx]
        td = er["date"]
        month_end = (td.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        known_end = min(td + dt.timedelta(days=1), month_end)

        r_num = 0.0
        r_mcv = 0.0
        c = td.replace(day=1)
        while c <= known_end:
            dr = dam_map[c]
            r_num += float(dr["mcp_rs_mwh"]) * float(dr["mcv_mwh"])
            r_mcv += float(dr["mcv_mwh"])
            c += dt.timedelta(days=1)

        anch_dates = [known_end - dt.timedelta(days=k) for k in range(window)]
        mcp_anchor = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in anch_dates]))
        mcv_anchor = float(np.mean([dam_map[d]["mcv_mwh"] for d in anch_dates]))

        p_num, p_mcv = r_num, r_mcv
        dc = known_end + dt.timedelta(days=1)
        while dc <= month_end:
            rm_d, rv_d = dow_cache[ym][dc.isoweekday()]
            pm = mcp_anchor * rm_d
            pv = mcv_anchor * rv_d
            p_num += pm * pv
            p_mcv += pv
            dc += dt.timedelta(days=1)

        fair_ddr = p_num / p_mcv
        edge = fair_ddr - float(er["close"])
        side = 1 if edge > 0 else -1
        e_sprd = float(er["spread_rs_med"])
        entry_fill = float(er["close"]) + side * 0.5 * e_sprd
        exit_fill = ddr
        entry_fee, exit_fee = exact_leg_fees_rs(entry_fill, exit_fill, side)

        mo_pnl = 0.0
        prev_mark = None
        for i, r in enumerate(rows):
            d = r["date"]
            close_px = float(r["close"])
            if i < entry_idx:
                d_pnl = 0.0
                s_act = 0
            elif i == entry_idx:
                d_pnl = side * (close_px - entry_fill) * LOT_MWH - entry_fee
                s_act = side
                prev_mark = close_px
            else:
                d_pnl = side * (close_px - prev_mark) * LOT_MWH
                s_act = side
                prev_mark = close_px
            daily_pnl[d] = daily_pnl.get(d, 0.0) + d_pnl
            daily_side[d] = s_act
            mo_pnl += d_pnl

        settle_pnl = side * (exit_fill - prev_mark) * LOT_MWH - exit_fee
        daily_pnl[month_end] = daily_pnl.get(month_end, 0.0) + settle_pnl
        daily_side.setdefault(month_end, 0)
        mo_pnl += settle_pnl

        gross_rs = side * (ddr - float(er["close"])) * LOT_MWH
        net_rs = gross_rs - 0.5 * e_sprd * LOT_MWH - (entry_fee + exit_fee)
        assert abs(net_rs - mo_pnl) < 1e-4, f"S3 MTM mismatch {ym}: {net_rs} vs {mo_pnl}"
        trades.append(
            {
                "ym": ym,
                "entry_date": td,
                "exit_date": month_end,
                "side": side,
                "entry_px": entry_fill,
                "exit_px": exit_fill,
                "net_rs": net_rs,
                "gross_rs": gross_rs,
                "sprd_rs": 0.5 * e_sprd * LOT_MWH,
                "fee_rs": entry_fee + exit_fee,
            }
        )
    return daily_pnl, trades, daily_side


def trades_to_daily_mtm(
    trades: list[dict],
    close_mid_map: dict[tuple[str, dt.date], float],
) -> tuple[dict[dt.date, float], dict[dt.date, int]]:
    """Exact daily MTM of 1-lot Strategy 1 trades (entry 14:00(t) -> exit Close(t+1))."""
    daily_pnl: dict[dt.date, float] = {}
    daily_side: dict[dt.date, int] = {}
    for tr in trades:
        ed = tr["entry_date"]
        xd = tr["exit_date"]
        tkr = tr["ticker"]
        side = tr["side"]
        e_px = tr["entry_px"]
        x_px = tr["exit_px"]
        e_fee, x_fee = exact_leg_fees_rs(e_px, x_px, side)

        if ed == xd:
            p = side * (x_px - e_px) * LOT_MWH - (e_fee + x_fee)
            daily_pnl[ed] = daily_pnl.get(ed, 0.0) + p
            daily_side[ed] = side
            continue

        # Mark at Close(t) mid; if missing on rare day, fall back to entry_px (neutral mark)
        mk = close_mid_map.get((tkr, ed), e_px)
        if not np.isfinite(mk):
            mk = e_px
        p_e = side * (mk - e_px) * LOT_MWH - e_fee
        p_x = side * (x_px - mk) * LOT_MWH - x_fee
        assert abs((p_e + p_x) - tr["net_rs"]) < 1e-4, f"S1 MTM mismatch {ed}->{xd}"
        daily_pnl[ed] = daily_pnl.get(ed, 0.0) + p_e
        daily_pnl[xd] = daily_pnl.get(xd, 0.0) + p_x
        daily_side[ed] = side
        daily_side[xd] = side
    return daily_pnl, daily_side


def daily_series_stats(dates: list[dt.date], pnl: np.ndarray, margin_rs: float) -> dict:
    """Standard daily-MTM performance metrics."""
    n = len(pnl)
    tot = float(pnl.sum())
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.maximum(0.0, cum))
    dd = cum - peak
    trough_i = int(np.argmin(dd))
    max_dd = float(dd[trough_i])
    peak_val = peak[trough_i]
    peak_i = int(np.argmax(cum[: trough_i + 1])) if peak_val > 0 else 0

    span_yrs = max((dates[-1] - dates[0]).days / 365.25, 0.25)
    ann_factor = n / span_yrs  # exact obs/yr (includes month-end settlement days if present)
    mu = float(pnl.mean())
    sd = float(pnl.std(ddof=1)) if n > 1 else 0.0
    sharpe = mu / (sd + 1e-12) * np.sqrt(ann_factor)

    downside = np.minimum(pnl, 0.0)
    down_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = mu / (down_dev + 1e-12) * np.sqrt(ann_factor)

    ann_pnl = tot / span_yrs
    calmar = ann_pnl / abs(max_dd) if max_dd < 0 else 999.0
    ann_roc = ann_pnl / margin_rs * 100.0 if margin_rs > 0 else 0.0

    # Monthly aggregation
    mo_map: dict[str, float] = {}
    for d, v in zip(dates, pnl):
        ym = d.strftime("%Y-%m")
        mo_map[ym] = mo_map.get(ym, 0.0) + float(v)
    mo_vals = np.array(list(mo_map.values()), dtype=np.float64)
    mo_keys = list(mo_map.keys())
    best_mi = int(np.argmax(mo_vals))
    worst_mi = int(np.argmin(mo_vals))
    mo_sh = float(mo_vals.mean() / (mo_vals.std(ddof=1) + 1e-12) * np.sqrt(12.0))

    worst_di = int(np.argmin(pnl))
    best_di = int(np.argmax(pnl))
    active = pnl[pnl != 0]

    return {
        "n_days": n,
        "n_active": int(len(active)),
        "total_rs": tot,
        "ann_pnl_rs": ann_pnl,
        "daily_sd_rs": sd,
        "sharpe": sharpe,
        "sortino": sortino,
        "mo_sharpe": mo_sh,
        "calmar": calmar,
        "max_dd_rs": max_dd,
        "dd_peak_date": dates[peak_i].isoformat(),
        "dd_trough_date": dates[trough_i].isoformat(),
        "worst_day_rs": float(pnl[worst_di]),
        "worst_day_date": dates[worst_di].isoformat(),
        "best_day_rs": float(pnl[best_di]),
        "best_day_date": dates[best_di].isoformat(),
        "best_mo_ym": mo_keys[best_mi],
        "best_mo_rs": float(mo_vals[best_mi]),
        "worst_mo_ym": mo_keys[worst_mi],
        "worst_mo_rs": float(mo_vals[worst_mi]),
        "pos_months": int(np.sum(mo_vals > 0)),
        "n_months": int(len(mo_vals)),
        "margin_rs": margin_rs,
        "ann_roc_pct": ann_roc,
        "monthly": mo_map,
    }


def fmt_rs(v: float) -> str:
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}₹{abs(v):,.0f}"


def fmt_rs_plain(v: float) -> str:
    sign = "-" if v < 0 else ""
    return f"{sign}₹{abs(v):,.0f}"


def t_stat_arr(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    sd = float(x.std(ddof=1))
    return float(x.mean() / (sd / np.sqrt(len(x)) + 1e-12))


def run_section2_calendar_spread(panel: pl.DataFrame, dam_daily: pl.DataFrame) -> list[str]:
    """Strategy 4 Candidate: M+1 - M Calendar Spread & Roll Behavior."""
    md: list[str] = []
    md.append("## 2. Strategy 4 Candidate — `M+1 − M` Calendar Spread & Roll Behavior\n")

    r1 = panel.filter(pl.col("rank") == 1).select(
        "date", "yr", "ym", "qtr",
        pl.col("ticker").alias("tkr1"),
        pl.col("expiry").alias("exp1"),
        pl.col("dte").alias("dte1"),
        pl.col("in_deliv"),
        pl.col("open_b").alias("b1_o"), pl.col("open_a").alias("a1_o"),
        pl.col("t1400_b").alias("b1_14"), pl.col("t1400_a").alias("a1_14"),
        pl.col("close_b").alias("b1_c"), pl.col("close_a").alias("a1_c"),
        pl.col("close_mid").alias("m1_c"),
        pl.col("med_spread").alias("sprd1_med"),
    )
    r2 = panel.filter(pl.col("rank") == 2).select(
        "date",
        pl.col("ticker").alias("tkr2"),
        pl.col("open_b").alias("b2_o"), pl.col("open_a").alias("a2_o"),
        pl.col("t1400_b").alias("b2_14"), pl.col("t1400_a").alias("a2_14"),
        pl.col("close_b").alias("b2_c"), pl.col("close_a").alias("a2_c"),
        pl.col("close_mid").alias("m2_c"),
        pl.col("med_spread").alias("sprd2_med"),
    )
    dam = (
        dam_daily.sort("date")
        .with_columns((pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"))
        .select((pl.col("date") - pl.duration(days=1)).alias("date"), "dam_chg_1d")
    )

    sp = (
        r1.join(r2, on="date", how="inner")
        .join(dam, on="date", how="left")
        .with_columns((pl.col("tkr1") + "|" + pl.col("tkr2")).alias("pair"))
        .sort("date")
        .with_columns(
            (pl.col("m2_c") - pl.col("m1_c")).alias("s_mid_c"),
            (0.5 * (pl.col("b2_14") + pl.col("a2_14")) - 0.5 * (pl.col("b1_14") + pl.col("a1_14"))).alias("s_mid_14"),
            # Executable spread entry/exit prices at close:
            # Long spread (Buy M+1, Sell M): pay a2 - b1, exit receive b2 - a1
            (pl.col("a2_c") - pl.col("b1_c")).alias("long_e_c"),
            (pl.col("b2_c") - pl.col("a1_c")).alias("long_x_c"),
            (pl.col("a2_14") - pl.col("b1_14")).alias("long_e_14"),
            (pl.col("b2_14") - pl.col("a1_14")).alias("long_x_14"),
            # 1-leg spreads at close
            (pl.col("a1_c") - pl.col("b1_c")).alias("sprd1_c"),
            (pl.col("a2_c") - pl.col("b2_c")).alias("sprd2_c"),
        )
        .with_columns(
            (pl.col("sprd1_c") + pl.col("sprd2_c")).alias("two_leg_sprd_c"),
        )
    )

    # Strictly same-pair lagged stats (avoiding roll jumps & NaN poisoning in Polars rolling!)
    sp_fin = sp.with_columns(
        pl.col("s_mid_c").fill_nan(None).alias("s_mid_c_clean")
    )
    sp_pair = sp_fin.sort(["pair", "date"]).with_columns(
        pl.col("s_mid_c_clean").diff().over("pair").alias("ds_1d"),
        pl.col("s_mid_c_clean").shift(1).rolling_mean(window_size=10, min_samples=5).over("pair").alias("mu10_p"),
        pl.col("s_mid_c_clean").shift(1).rolling_std(window_size=10, min_samples=5).over("pair").alias("sd10_p"),
        pl.col("s_mid_c_clean").shift(1).rolling_mean(window_size=20, min_samples=10).over("pair").alias("mu20_p"),
        pl.col("s_mid_c_clean").shift(1).rolling_std(window_size=20, min_samples=10).over("pair").alias("sd20_p"),
    )
    # Continuous rank spread stats (for 10d/20d z-score across rolls, NaN-safe!)
    sp_cont = sp_fin.filter(pl.col("s_mid_c").is_finite()).sort("date").with_columns(
        pl.col("s_mid_c").shift(1).rolling_mean(window_size=10, min_samples=10).alias("mu10_c"),
        pl.col("s_mid_c").shift(1).rolling_std(window_size=10, min_samples=10).alias("sd10_c"),
        pl.col("s_mid_c").shift(1).rolling_mean(window_size=20, min_samples=20).alias("mu20_c"),
        pl.col("s_mid_c").shift(1).rolling_std(window_size=20, min_samples=20).alias("sd20_c"),
    ).select("date", "mu10_c", "sd10_c", "mu20_c", "sd20_c")

    sp = sp_pair.join(sp_cont, on="date", how="left").sort(["pair", "date"]).with_columns(
        ((pl.col("s_mid_c") - pl.col("mu10_p")) / (pl.col("sd10_p") + 1e-9)).alias("z10_p"),
        ((pl.col("s_mid_c") - pl.col("mu20_p")) / (pl.col("sd20_p") + 1e-9)).alias("z20_p"),
        ((pl.col("s_mid_c") - pl.col("mu10_c")) / (pl.col("sd10_c") + 1e-9)).alias("z10_c"),
        ((pl.col("s_mid_c") - pl.col("mu20_c")) / (pl.col("sd20_c") + 1e-9)).alias("z20_c"),
        # Forward same-pair executable close prices (strictly same pair!)
        pl.col("date").shift(-1).over("pair").alias("d_p1"),
        pl.col("date").shift(-3).over("pair").alias("d_p3"),
        pl.col("date").shift(-5).over("pair").alias("d_p5"),
        pl.col("b1_c").shift(-1).over("pair").alias("p1_b1"), pl.col("a1_c").shift(-1).over("pair").alias("p1_a1"),
        pl.col("b2_c").shift(-1).over("pair").alias("p1_b2"), pl.col("a2_c").shift(-1).over("pair").alias("p1_a2"),
        pl.col("b1_c").shift(-3).over("pair").alias("p3_b1"), pl.col("a1_c").shift(-3).over("pair").alias("p3_a1"),
        pl.col("b2_c").shift(-3).over("pair").alias("p3_b2"), pl.col("a2_c").shift(-3).over("pair").alias("p3_a2"),
        pl.col("b1_c").shift(-5).over("pair").alias("p5_b1"), pl.col("a1_c").shift(-5).over("pair").alias("p5_a1"),
        pl.col("b2_c").shift(-5).over("pair").alias("p5_b2"), pl.col("a2_c").shift(-5).over("pair").alias("p5_a2"),
        pl.col("s_mid_c").shift(-1).over("pair").alias("p1_s_mid"),
        pl.col("s_mid_c").shift(-3).over("pair").alias("p3_s_mid"),
        pl.col("s_mid_c").shift(-5).over("pair").alias("p5_s_mid"),
    )

    valid_c = sp.filter(pl.col("s_mid_c").is_finite() & pl.col("two_leg_sprd_c").is_finite())
    s_arr = valid_c["s_mid_c"].to_numpy()
    ds_arr = valid_c.filter(pl.col("ds_1d").is_finite())["ds_1d"].to_numpy()
    rt_cost_med = float(np.median(valid_c["two_leg_sprd_c"].to_numpy())) + 2.0 * 1.804
    rt_cost_med_day = float(np.median(valid_c["sprd1_med"].to_numpy() + valid_c["sprd2_med"].to_numpy())) + 2.0 * 1.804

    md.append("### 2.1 Descriptive Profile & Friction Reality\n")
    md.append(
        f"- Overlapping days with valid Close L1 quotes on BOTH Rank 1 & Rank 2: **{valid_c.height}** days "
        f"(total paired rows: {sp.height})."
    )
    md.append(
        f"- Spread `M+1 − M` (Close mid): mean **{s_arr.mean():+.1f} ₹/MWh**, std **{s_arr.std():.1f}**, "
        f"min **{s_arr.min():+.1f}**, median **{np.median(s_arr):+.1f}**, max **{s_arr.max():+.1f}**."
    )
    md.append(
        f"- Daily same-pair `|Δ(M+1 − M)|`: mean **{np.abs(ds_arr).mean():.1f} ₹/MWh**, median **{np.median(np.abs(ds_arr)):.1f} ₹/MWh**."
    )
    md.append(
        f"- Same-pair lag-1 autocorrelation of `ΔS`: **{np.corrcoef(ds_arr[:-1], ds_arr[1:])[0,1]:+.3f}**."
    )
    md.append(
        f"- **Estimated 2-leg RT taker friction** (both legs' bid/ask spreads + 2× exact MCX fees): "
        f"**₹{rt_cost_med_day:.1f}/MWh** (using daily median quotes) / **₹{rt_cost_med:.1f}/MWh** (using Close snapshot quotes) — "
        f"roughly **{rt_cost_med_day*LOT_MWH:,.0f}–{rt_cost_med*LOT_MWH:,.0f} ₹/lot pair** per round-trip!\n"
    )

    def sim_spread_trades(
        df_sig: pl.DataFrame,
        sig_expr_col: str,
        e_b1: str, e_a1: str, e_b2: str, e_a2: str,
        x_b1: str, x_a1: str, x_b2: str, x_a2: str,
        xd_col: str,
        fade: bool = True,
    ) -> dict:
        """Exact non-overlapping 2-leg calendar spread simulator.
        side = +1 => Long spread (Buy M+1 @ ask2, Sell M @ bid1); exit Sell M+1 @ bid2, Buy M @ ask1.
        side = -1 => Short spread (Sell M+1 @ bid2, Buy M @ ask1); exit Buy M+1 @ ask2, Sell M @ bid1.
        """
        sub = df_sig.sort("date")
        last_exit = dt.date(1900, 1, 1)
        mids: list[float] = []
        nets: list[float] = []
        sprds: list[float] = []
        fees: list[float] = []
        for r in sub.iter_rows(named=True):
            ed = r["date"]
            if ed < last_exit:
                continue
            xd = r[xd_col]
            if xd is None:
                continue
            vals = [r[e_b1], r[e_a1], r[e_b2], r[e_a2], r[x_b1], r[x_a1], r[x_b2], r[x_a2], r[sig_expr_col]]
            if any(v is None or not np.isfinite(v) for v in vals) or r[sig_expr_col] == 0:
                continue
            raw_s = 1 if r[sig_expr_col] > 0 else -1
            side = -raw_s if fade else raw_s
            eb1, ea1, eb2, ea2 = float(r[e_b1]), float(r[e_a1]), float(r[e_b2]), float(r[e_a2])
            xb1, xa1, xb2, xa2 = float(r[x_b1]), float(r[x_a1]), float(r[x_b2]), float(r[x_a2])

            if side > 0:  # Long M+1, Short M
                buy2, sell2 = ea2, xb2
                sell1, buy1 = eb1, xa1
            else:         # Short M+1, Long M
                sell2, buy2 = eb2, xa2
                buy1, sell1 = ea1, xb1

            gross_mwh = (sell2 - buy2) + (sell1 - buy1)
            mid_e = 0.5 * (eb2 + ea2) - 0.5 * (eb1 + ea1)
            mid_x = 0.5 * (xb2 + xa2) - 0.5 * (xb1 + xa1)
            mid_mwh = side * (mid_x - mid_e)
            fee_rs = exact_rt_fee_rs(buy1, sell1) + exact_rt_fee_rs(buy2, sell2)
            net_rs = gross_mwh * LOT_MWH - fee_rs
            sprd_rs = (mid_mwh - gross_mwh) * LOT_MWH

            last_exit = xd
            mids.append(mid_mwh)
            nets.append(net_rs)
            sprds.append(sprd_rs)
            fees.append(fee_rs)

        if len(nets) == 0:
            return {"n": 0}
        na = np.array(nets)
        ma = np.array(mids)
        sa = np.array(sprds)
        fa = np.array(fees)
        wins = na[na > 0]
        losses = na[na <= 0]
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else 999.0
        return {
            "n": len(na),
            "mid_mwh": float(ma.mean()),
            "mid_hit": float(np.mean(ma > 0) * 100.0),
            "mid_t": t_stat_arr(ma),
            "sprd_mwh": float(sa.mean() / LOT_MWH),
            "fee_mwh": float(fa.mean() / LOT_MWH),
            "net_mwh": float(na.mean() / LOT_MWH),
            "tot_net_rs": float(na.sum()),
            "wr": float(len(wins) / len(na) * 100.0),
            "pf": pf,
            "net_t": t_stat_arr(na),
        }

    md.append("### 2.2 Mean-Reversion Z-Score Test (Strictly Same Pair, Non-Overlapping, 2-Leg Bid/Ask + 2× Fees)\n")
    md.append("| Lookback | Z-Thr | Hold | n | Mid Avg (₹/MWh) | Mid Hit% | Mid t | 2-Leg Sprd (₹/MWh) | 2× Fee | Net Avg (₹/MWh) | Total Net ₹ | WR% | Net t |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lb_lbl, zcol in [
        ("10d (same-pair)", "z10_p"),
        ("10d (cont rank)", "z10_c"),
        ("20d (same-pair)", "z20_p"),
        ("20d (cont rank)", "z20_c"),
    ]:
        for zthr in [1.0, 1.5, 2.0]:
            for h, xb1, xa1, xb2, xa2, xdc in [
                (1, "p1_b1", "p1_a1", "p1_b2", "p1_a2", "d_p1"),
                (3, "p3_b1", "p3_a1", "p3_b2", "p3_a2", "d_p3"),
                (5, "p5_b1", "p5_a1", "p5_b2", "p5_a2", "d_p5"),
            ]:
                sub = sp.filter(pl.col(zcol).is_finite() & (pl.col(zcol).abs() >= zthr))
                st = sim_spread_trades(sub, zcol, "b1_c", "a1_c", "b2_c", "a2_c", xb1, xa1, xb2, xa2, xdc, fade=True)
                if st["n"] < 3:
                    md.append(f"| {lb_lbl} | {zthr:.1f} | {h}d | {st['n']} | — | — | — | — | — | — | — | — | — |")
                else:
                    md.append(
                        f"| {lb_lbl} | {zthr:.1f} | {h}d | {st['n']} | {st['mid_mwh']:+.1f} | {st['mid_hit']:.1f}% | "
                        f"{st['mid_t']:+.2f} | {st['sprd_mwh']:.1f} | {st['fee_mwh']:.2f} | **{st['net_mwh']:+.1f}** | "
                        f"**{fmt_rs(st['tot_net_rs'])}** | {st['wr']:.1f}% | {st['net_t']:+.2f} |"
                    )
    md.append("")
    md.append("#### 2.2b Exploratory Diagnostic: Calendar Spread **Momentum** (Follow `z` Instead of Fade — Post-Hoc!)\n")
    md.append("> *Post-hoc note:* Because `ΔS` lag-1 ACF is positive (`+0.33`), mean-reversion lost severely; table below checks the opposite sign purely as a hypothesis for **out-of-sample** paper testing.\n")
    md.append("| Lookback | Z-Thr | Hold | n | Mid Avg (₹/MWh) | Mid Hit% | Mid t | 2-Leg Sprd | 2× Fee | Net Avg (₹/MWh) | Total Net ₹ | WR% | Net t |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lb_lbl, zcol in [("10d (same-pair)", "z10_p"), ("20d (same-pair)", "z20_p")]:
        for zthr in [1.0, 1.5, 2.0]:
            for h, xb1, xa1, xb2, xa2, xdc in [
                (1, "p1_b1", "p1_a1", "p1_b2", "p1_a2", "d_p1"),
                (3, "p3_b1", "p3_a1", "p3_b2", "p3_a2", "d_p3"),
            ]:
                sub = sp.filter(pl.col(zcol).is_finite() & (pl.col(zcol).abs() >= zthr))
                st = sim_spread_trades(sub, zcol, "b1_c", "a1_c", "b2_c", "a2_c", xb1, xa1, xb2, xa2, xdc, fade=False)
                if st["n"] < 3:
                    continue
                md.append(
                    f"| {lb_lbl} | {zthr:.1f} | {h}d | {st['n']} | {st['mid_mwh']:+.1f} | {st['mid_hit']:.1f}% | "
                    f"{st['mid_t']:+.2f} | {st['sprd_mwh']:.1f} | {st['fee_mwh']:.2f} | **{st['net_mwh']:+.1f}** | "
                    f"**{fmt_rs(st['tot_net_rs'])}** | {st['wr']:.1f}% | {st['net_t']:+.2f} |"
                )
    md.append("")
    # 2.3 Carry / Convergence across delivery month by DTE bucket
    md.append("### 2.3 Carry / Convergence of `M+1 − M` Across the Delivery Month (Same Pair)\n")
    sp_dte = sp.filter(pl.col("d_p1").is_not_null() & pl.col("s_mid_c").is_finite() & pl.col("p1_s_mid").is_finite()).with_columns(
        (pl.col("p1_s_mid") - pl.col("s_mid_c")).alias("fwd_ds1"),
        pl.when(pl.col("dte1") <= 3).then(pl.lit("0-3d"))
        .when(pl.col("dte1") <= 7).then(pl.lit("4-7d"))
        .when(pl.col("dte1") <= 14).then(pl.lit("8-14d"))
        .when(pl.col("dte1") <= 21).then(pl.lit("15-21d"))
        .otherwise(pl.lit("22d+"))
        .alias("dte_bin"),
    )
    md.append("| DTE Bin (Rank 1) | n | Mean `M+1−M` (₹/MWh) | Mean 1d `Δ(M+1−M)` | Std 1d `ΔS` | t-stat | Med 2-Leg Sprd |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for b in ["22d+", "15-21d", "8-14d", "4-7d", "0-3d"]:
        sub = sp_dte.filter(pl.col("dte_bin") == b)
        if sub.is_empty():
            continue
        ds1 = sub["fwd_ds1"].to_numpy()
        sm = sub["s_mid_c"].to_numpy()
        sp2 = (sub["sprd1_med"] + sub["sprd2_med"]).to_numpy()
        md.append(
            f"| {b} | {sub.height} | {sm.mean():+.1f} | {ds1.mean():+.2f} | {ds1.std():.1f} | {t_stat_arr(ds1):+.2f} | {np.median(sp2):.1f} |"
        )
    md.append("")

    # Also test Start-of-month -> Last common day of month carry per unique pair
    md.append("#### Pair-Level Month-Start → Pre-Expiry `M+1 − M` Evolution\n")
    md.append("| Pair (`M | M+1`) | Days | Start `S` | End `S` | `ΔS` (₹/MWh) |")
    md.append("|---|---:|---:|---:|---:|")
    pair_changes = []
    for p_name in sorted(valid_c["pair"].unique().to_list()):
        sub = valid_c.filter((pl.col("pair") == p_name) & pl.col("in_deliv")).sort("date")
        if sub.height < 5:
            continue
        s0 = float(sub["s_mid_c"][0])
        s1 = float(sub["s_mid_c"][-1])
        pair_changes.append(s1 - s0)
        short_p = p_name.replace("ELECDMBL", "").replace("FUT.MCX", "")
        md.append(f"| {short_p} | {sub.height} | {s0:+.1f} | {s1:+.1f} | {s1-s0:+.1f} |")
    pc = np.array(pair_changes)
    md.append(f"\n- Across **{len(pc)}** delivery-month pairs: mean `Δ(M+1 − M)` = **{pc.mean():+.1f} ₹/MWh** (std {pc.std():.1f}, t = **{t_stat_arr(pc):+.2f}**, positive {int((pc>0).sum())}/{len(pc)}).\n")

    # 2.4 Response to big D-1 DAM(t+1) jumps (affect Rank 1 DDR, NOT Rank 2 DDR!)
    md.append("### 2.4 Calendar Spread Response to Big D-1 `DAM(t+1)` Jumps (14:00 Entry, Short `M+1−M` When `ΔDAM > 0`)\n")
    md.append("Logic: positive `DAM(t+1)` directly raises **Rank 1's** DDR, not Rank 2's → expect `M+1 − M` to **fall** (`side = -sign(dam_chg_1d)`).\n")
    md.append("| Filter | Exit | n | Mid Avg (₹/MWh) | Mid Hit% | Mid t | 2-Leg Sprd | 2× Fee | Net Avg (₹/MWh) | Total Net ₹ | WR% | Net t |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for thr in [300, 500]:
        sub_ev = sp.filter(pl.col("in_deliv") & pl.col("dam_chg_1d").is_finite() & (pl.col("dam_chg_1d").abs() >= thr))
        for h_lbl, xb1, xa1, xb2, xa2, xdc in [
            ("Close(t)", "b1_c", "a1_c", "b2_c", "a2_c", "date"),
            ("Close(t+1)", "p1_b1", "p1_a1", "p1_b2", "p1_a2", "d_p1"),
            ("Close(t+3)", "p3_b1", "p3_a1", "p3_b2", "p3_a2", "d_p3"),
        ]:
            st = sim_spread_trades(sub_ev, "dam_chg_1d", "b1_14", "a1_14", "b2_14", "a2_14", xb1, xa1, xb2, xa2, xdc, fade=True)
            if st["n"] < 3:
                md.append(f"| `|Δ1d|>={thr}` | {h_lbl} | {st['n']} | — | — | — | — | — | — | — | — | — |")
            else:
                md.append(
                    f"| `|Δ1d|>={thr}` | {h_lbl} | {st['n']} | {st['mid_mwh']:+.1f} | {st['mid_hit']:.1f}% | "
                    f"{st['mid_t']:+.2f} | {st['sprd_mwh']:.1f} | {st['fee_mwh']:.2f} | **{st['net_mwh']:+.1f}** | "
                    f"**{fmt_rs(st['tot_net_rs'])}** | {st['wr']:.1f}% | {st['net_t']:+.2f} |"
                )
    md.append("")
    # Check outright Rank 1 vs Rank 2 move on same events for intuition
    md.append("#### Outright Leg Decomposition on `|Δ1d|>=300` (`in_deliv`, `14:00(t) -> Close(t+1)`)\n")
    sub_dec = sp.filter(
        pl.col("in_deliv") & pl.col("dam_chg_1d").is_finite() & (pl.col("dam_chg_1d").abs() >= 300)
        & pl.col("b1_14").is_finite() & pl.col("b2_14").is_finite()
        & pl.col("p1_b1").is_finite() & pl.col("p1_b2").is_finite()
    )
    sgn = np.sign(sub_dec["dam_chg_1d"].to_numpy())
    r1_mv = sgn * (0.5 * (sub_dec["p1_b1"] + sub_dec["p1_a1"]).to_numpy() - 0.5 * (sub_dec["b1_14"] + sub_dec["a1_14"]).to_numpy())
    r2_mv = sgn * (0.5 * (sub_dec["p1_b2"] + sub_dec["p1_a2"]).to_numpy() - 0.5 * (sub_dec["b2_14"] + sub_dec["a2_14"]).to_numpy())
    sp_mv = r1_mv - r2_mv
    md.append(
        f"- Matched days **n={sub_dec.height}**: signed `M` (Rank 1) mid move = **{r1_mv.mean():+.1f} ₹/MWh** (t={t_stat_arr(r1_mv):+.2f}) | "
        f"signed `M+1` (Rank 2) mid move = **{r2_mv.mean():+.1f} ₹/MWh** (t={t_stat_arr(r2_mv):+.2f}) | "
        f"spread (`M − (M+1)`) mid move = **{sp_mv.mean():+.1f} ₹/MWh** (t={t_stat_arr(sp_mv):+.2f}).\n"
    )
    return md


def run_section3_dow_and_overnight(r1: pl.DataFrame) -> list[str]:
    """Strategy 5 Candidate: Day-of-Week / Intra-Week, Overnight Gap, Weekend Gap & DTE 0-3."""
    md: list[str] = []
    md.append("## 3. Strategy 5 Candidate — Day-of-Week, Overnight / Weekend Gaps & Expiry-Week (`DTE 0–3`)\n")
    md.append("> Multiple-testing warning: scanning ~20 weekday/gap buckets guarantees ~1 bucket with `|t| ≈ 2` by chance alone; check **2025 vs 2026 sign consistency** and **real taker net**!\n")

    def leg_stats(df: pl.DataFrame, eb_c: str, ea_c: str, xb_c: str, xa_c: str) -> dict:
        s = df.filter(pl.col(eb_c).is_finite() & pl.col(ea_c).is_finite() & pl.col(xb_c).is_finite() & pl.col(xa_c).is_finite())
        if s.height < 3:
            return {"n": s.height}
        eb, ea, xb, xa = s[eb_c].to_numpy(), s[ea_c].to_numpy(), s[xb_c].to_numpy(), s[xa_c].to_numpy()
        mid = 0.5 * (xb + xa) - 0.5 * (eb + ea)
        fee = np.array([exact_rt_fee_rs(ea[i], xb[i]) / LOT_MWH for i in range(len(eb))])
        long_tk = (xb - ea) - fee
        fee_s = np.array([exact_rt_fee_rs(xa[i], eb[i]) / LOT_MWH for i in range(len(eb))])
        short_tk = (eb - xa) - fee_s
        yr = s["yr"].to_numpy()
        m25 = mid[yr == 2025]
        m26 = mid[yr == 2026]
        return {
            "n": s.height,
            "mid": float(mid.mean()),
            "std": float(mid.std(ddof=1)),
            "hit_up": float(np.mean(mid > 0) * 100.0),
            "t": t_stat_arr(mid),
            "m25": float(m25.mean()) if len(m25) else float("nan"),
            "n25": int(len(m25)),
            "m26": float(m26.mean()) if len(m26) else float("nan"),
            "n26": int(len(m26)),
            "long_tk": float(long_tk.mean()),
            "long_tk_t": t_stat_arr(long_tk),
            "short_tk": float(short_tk.mean()),
            "short_tk_t": t_stat_arr(short_tk),
        }

    def fmt_st(label: str, st: dict) -> str:
        if st["n"] < 3:
            return f"| {label} | {st['n']} | — | — | — | — | — | — | — |"
        best_side = "L" if st["long_tk"] >= st["short_tk"] else "S"
        best_val = max(st["long_tk"], st["short_tk"])
        best_t = st["long_tk_t"] if best_side == "L" else st["short_tk_t"]
        m25_s = f"{st['m25']:+.1f} ({st['n25']})" if np.isfinite(st["m25"]) else "—"
        m26_s = f"{st['m26']:+.1f} ({st['n26']})" if np.isfinite(st["m26"]) else "—"
        return (
            f"| {label} | {st['n']} | {st['mid']:+.1f} | {st['hit_up']:.1f}% | {st['t']:+.2f} | "
            f"{m25_s} | {m26_s} | {st['long_tk']:+.1f} / {st['short_tk']:+.1f} | **{best_side}: {best_val:+.1f} ({best_t:+.2f})** |"
        )

    # 3.1 Intraday Open(t) -> Close(t) by weekday (ALL Rank 1)
    md.append("### 3.1 Intraday `Open(t) → Close(t)` by Weekday (Rank 1, All Days)\n")
    md.append("| Weekday | n | Mid (₹/MWh) | % Up | t-stat | 2025 Mid (n) | 2026 Mid (n) | Long / Short Taker | Best Taker (t) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dow in [1, 2, 3, 4, 5]:
        st = leg_stats(r1.filter(pl.col("dow") == dow), "open_b", "open_a", "close_b", "close_a")
        md.append(fmt_st(DOW_NAMES[dow], st))
    md.append(fmt_st("ALL Weekdays", leg_stats(r1, "open_b", "open_a", "close_b", "close_a")))
    md.append("")

    # 3.2 Overnight Close(t) -> Open(t+1) by entry weekday (strictly same contract)
    md.append("### 3.2 Overnight Gap `Close(t) → Next Open(t+1)` by Entry Weekday (Rank 1, Same Contract)\n")
    md.append("| Entry Day → Next Day | n | Mid (₹/MWh) | % Up | t-stat | 2025 Mid (n) | 2026 Mid (n) | Long / Short Taker | Best Taker (t) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dow in [1, 2, 3, 4, 5]:
        st = leg_stats(r1.filter(pl.col("dow") == dow), "close_b", "close_a", "p1_open_b", "p1_open_a")
        md.append(fmt_st(f"{DOW_NAMES[dow]} Close → Next Open", st))
    # Explicit weekend gaps (>=3 calendar days) vs 1-day overnight
    md.append(fmt_st("1d Overnight (`gap == 1`)", leg_stats(r1.filter(pl.col("gap_days") == 1), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append(fmt_st("**Fri Close → Mon Open (`dow=5,nxt=1`)**", leg_stats(r1.filter((pl.col("dow") == 5) & (pl.col("nxt_dow") == 1)), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append(fmt_st("Multi-day Gap (`gap >= 3` incl hol)", leg_stats(r1.filter(pl.col("gap_days") >= 3), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append(fmt_st("ALL Overnights", leg_stats(r1, "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append("")

    # 3.3 Check in-delivery month ONLY for Fri->Mon and weekdays (smaller n, cleaner fundamental link)
    md.append("### 3.3 Intraday & Overnight in **Delivery Month Only** (Rank 1)\n")
    r1_d = r1.filter(pl.col("in_deliv"))
    md.append("| Slice | n | Mid (₹/MWh) | % Up | t-stat | 2025 Mid (n) | 2026 Mid (n) | Long / Short Taker | Best Taker (t) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dow in [1, 2, 3, 4, 5]:
        md.append(fmt_st(f"Intraday {DOW_NAMES[dow]}", leg_stats(r1_d.filter(pl.col("dow") == dow), "open_b", "open_a", "close_b", "close_a")))
    for dow in [1, 2, 3, 4]:
        md.append(fmt_st(f"Overnight {DOW_NAMES[dow]}→next", leg_stats(r1_d.filter(pl.col("dow") == dow), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append(fmt_st("Overnight Fri→Mon (`in_deliv`)", leg_stats(r1_d.filter((pl.col("dow") == 5) & (pl.col("nxt_dow") == 1)), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append("")

    # 3.4 DTE 0-3 expiry-week behavior on Rank 1
    md.append("### 3.4 Expiry-Week Behavior (`DTE 0–3` vs `DTE 4+` on Rank 1)\n")
    md.append("| Regime | n | Mid (₹/MWh) | % Up | t-stat | 2025 Mid (n) | 2026 Mid (n) | Long / Short Taker | Best Taker (t) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    md.append(fmt_st("`DTE 0–3` Intraday Open→Close (excl DTE=0)", leg_stats(r1.filter((pl.col("dte") >= 1) & (pl.col("dte") <= 3)), "open_b", "open_a", "close_b", "close_a")))
    md.append(fmt_st("`DTE 0` Expiry Day Open→Noon", leg_stats(r1.filter(pl.col("dte") == 0), "open_b", "open_a", "noon_b", "noon_a")))
    md.append(fmt_st("`DTE 0–3` Overnight Close→Next Open", leg_stats(r1.filter((pl.col("dte") >= 0) & (pl.col("dte") <= 3)), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append(fmt_st("`DTE 4+` Intraday Open→Close", leg_stats(r1.filter(pl.col("dte") >= 4), "open_b", "open_a", "close_b", "close_a")))
    md.append(fmt_st("`DTE 4+` Overnight Close→Next Open", leg_stats(r1.filter(pl.col("dte") >= 4), "close_b", "close_a", "p1_open_b", "p1_open_a")))
    md.append("")

    # Extra expiry-week microstructure summary (spread, volume, |Δclose|, convergence to DDR)
    r1_cc = r1.sort(["ticker", "date"]).with_columns(
        pl.when(pl.col("dte") == 0)
        .then(pl.col("noon_mid") - pl.col("close_mid").shift(1).over("ticker"))
        .otherwise(pl.col("ret_cc_t"))
        .alias("ret_cc_clean")
    )
    exp_rows = []
    for lbl, filt in [("DTE 0 (*noon*)", pl.col("dte") == 0), ("DTE 1-3", (pl.col("dte") >= 1) & (pl.col("dte") <= 3)), ("DTE 4-7", (pl.col("dte") >= 4) & (pl.col("dte") <= 7)), ("DTE 8+", pl.col("dte") >= 8)]:
        sub = r1_cc.filter(filt)
        rc = sub.filter(pl.col("ret_cc_clean").is_finite())["ret_cc_clean"].to_numpy()
        if len(rc) == 0:
            exp_rows.append(f"| {lbl} | {sub.height} | {float(sub['med_spread'].median()):.1f} | {float(sub['vol_lots'].median()):,.0f} | — | — | — |")
        else:
            exp_rows.append(
                f"| {lbl} | {sub.height} | {float(sub['med_spread'].median()):.1f} | {float(sub['vol_lots'].median()):,.0f} | "
                f"{rc.mean():+.1f} | {np.abs(rc).mean():.1f} | {t_stat_arr(rc):+.2f} |"
            )
    md.append("#### Expiry-Week Liquidity & Volatility Profile\n")
    md.append("| Bucket | Days | Med Spread (₹/MWh) | Med Vol (lots) | Mean `ΔClose` | Mean `|ΔClose|` | t-stat `ΔClose` |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    md.extend(exp_rows)
    md.append("")
    return md


def main() -> int:
    print("Loading TickData/ (373 zips) + IEX DAM daily + MCX daily summary...")
    panel = load_full_intraday_panel()
    dam_daily = pl.read_parquet(IEX_DAILY).sort("date")
    mcx_daily = pl.read_parquet(MCX_DAILY).sort("date")
    r1 = enrich_rank1(panel, dam_daily)
    print(f"Loaded {panel.height} rank 1/2 rows ({r1.height} Rank 1 days, {r1['date'].min()} -> {r1['date'].max()}).")

    # Base Strategy 1 filtered frame
    r1_deliv = r1.filter(pl.col("in_deliv") & pl.col("dam_chg_1d").is_finite())
    r1_combo = r1_deliv.filter(pl.col("ret_prev_day").is_finite() & (pl.col("dam_chg_1d") * pl.col("ret_prev_day") > 0))

    md: list[str] = []
    md.append("# MCX `ELECDMBL` — Rigorous Stress-Testing, Candidates 4 & 5, and Multi-Strategy Portfolio (6)\n")
    md.append(
        f"- **Dataset:** 373 `TickData/` zips (`{r1['date'].min()}` → `{r1['date'].max()}`), "
        f"`dam_daily.parquet` (`{dam_daily['date'].min()}` → `{dam_daily['date'].max()}`), "
        f"`daily_summary.parquet` (`{mcx_daily['date'].min()}` → `{mcx_daily['date'].max()}`)."
    )
    md.append("- **Execution rules:** Strictly zero look-ahead, real L1 Bid/Ask fills, exact MCX RT fee formula at actual trade prices (₹20/order brok, ₹2.10/lakh MCX, ₹10/cr SEBI, 18% GST on brok+MCX+SEBI, 0.01% CTT sell, 0.002% stamp buy), `1 lot = 50 MWh`, strictly non-overlapping 1-lot positions.\n")

    # =========================================================================
    # SECTION 1: STRATEGY 1 EXHAUSTIVE STRESS TEST
    # =========================================================================
    md.append("## 1. Strategy 1 Exhaustive Stress Test (D-1 DAM `Δ1d`, Rank 1, Delivery Month)\n")

    base_dam_trades = simulate_s1(r1_deliv.filter(pl.col("dam_chg_1d").abs() >= 300), "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
    base_combo_trades = simulate_s1(r1_combo.filter(pl.col("dam_chg_1d").abs() >= 300), "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
    base_dam_s = summarize_trades(base_dam_trades)
    base_combo_s = summarize_trades(base_combo_trades)
    print(f"Baseline S1 dam_taker   (|Δ1d|>=300): n={base_dam_s['n']}, net={fmt_rs(base_dam_s['net_rs'])}, Sh={base_dam_s['sharpe']:+.2f}, MaxDD={fmt_rs_plain(base_dam_s['max_dd_rs'])}")
    print(f"Baseline S1 combo_taker (|Δ1d|>=300): n={base_combo_s['n']}, net={fmt_rs(base_combo_s['net_rs'])}, Sh={base_combo_s['sharpe']:+.2f}, MaxDD={fmt_rs_plain(base_combo_s['max_dd_rs'])}")

    # 1.1 Threshold sensitivity plateau
    md.append("### 1.1 Threshold Sensitivity Plateau (`14:00(t) → Close(t+1)`, Non-Overlapping 1 Lot)\n")
    md.append("#### (a) Standalone `dam_taker` (`|Δ1d| >= thr`)\n")
    md.append("| Threshold | n | Net ₹ | Avg ₹/MWh | Gross ₹ | Sprd ₹ | Fee ₹ | WR% | PF | t-stat | Trade Sh | MaxDD ₹ | Calmar |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for thr in [150, 200, 250, 300, 350, 400, 500, 750]:
        tr = simulate_s1(r1_deliv.filter(pl.col("dam_chg_1d").abs() >= thr), "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
        s = summarize_trades(tr)
        mark = " **" if thr == 300 else " "
        endm = "**" if thr == 300 else ""
        md.append(
            f"|{mark}`≥{thr}`{endm} | {s['n']} | **{fmt_rs(s['net_rs'])}** | {s['avg_mwh']:+.2f} | {fmt_rs(s['gross_rs'])} | "
            f"{fmt_rs_plain(s['sprd_rs'])} | {fmt_rs_plain(s['fee_rs'])} | {s['wr']:.1f}% | {s['pf']:.2f} | {s['t_stat']:+.2f} | "
            f"{s['sharpe']:+.2f} | {fmt_rs_plain(s['max_dd_rs'])} | {s['calmar']:+.2f} |"
        )
    md.append("")

    # Also marginal buckets to see monotonicity
    md.append("#### (b) Marginal `|Δ1d|` Buckets (All Qualifying Days, Check Monotonicity)\n")
    md.append("| Bucket `|Δ1d|` | n | Net ₹ | Avg ₹/MWh | WR% | PF | t-stat |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    buckets = [(0, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 400), (400, 500), (500, 750), (750, 100000)]
    for lo, hi in buckets:
        lbl = f"[{lo}, ∞)" if hi > 10000 else f"[{lo}, {hi})"
        sub = r1_deliv.filter((pl.col("dam_chg_1d").abs() >= lo) & (pl.col("dam_chg_1d").abs() < hi))
        tr = simulate_s1(sub, "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
        s = summarize_trades(tr)
        md.append(f"| `{lbl}` | {s['n']} | {fmt_rs(s['net_rs'])} | {s['avg_mwh']:+.2f} | {s['wr']:.1f}% | {s['pf']:.2f} | {s['t_stat']:+.2f} |")
    md.append("")

    # Also combo_taker threshold plateau
    md.append("#### (c) `combo_taker` (`|Δ1d| >= thr` AND agrees with `ret_prev_day`)\n")
    md.append("| Threshold | n | Net ₹ | Avg ₹/MWh | WR% | PF | t-stat | Trade Sh | MaxDD ₹ | Calmar |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for thr in [150, 200, 250, 300, 350, 400, 500, 750]:
        tr = simulate_s1(r1_combo.filter(pl.col("dam_chg_1d").abs() >= thr), "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
        s = summarize_trades(tr)
        mark = " **" if thr == 300 else " "
        endm = "**" if thr == 300 else ""
        md.append(
            f"|{mark}`≥{thr}`{endm} | {s['n']} | **{fmt_rs(s['net_rs'])}** | {s['avg_mwh']:+.2f} | {s['wr']:.1f}% | "
            f"{s['pf']:.2f} | {s['t_stat']:+.2f} | {s['sharpe']:+.2f} | {fmt_rs_plain(s['max_dd_rs'])} | {s['calmar']:+.2f} |"
        )
    md.append("")

    # 1.2 Entry-time sweep
    md.append("### 1.2 Entry-Time Sweep (`|Δ1d| >= 300`, Taker, 1 Lot Non-Overlapping)\n")
    md.append("#### (a) Entry `T(t) → Close(t+1)` (`dam_taker`)\n")
    md.append("| Entry Time (IST) | n | Net ₹ | Avg ₹/MWh | Med Sprd | WR% | PF | t-stat | Trade Sh | MaxDD ₹ |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    entry_specs = [
        ("13:30", "t1330_b", "t1330_a", 1330),
        ("14:00", "t1400_b", "t1400_a", 1400),
        ("14:30", "t1430_b", "t1430_a", 1430),
        ("15:00", "t1500_b", "t1500_a", 1500),
        ("15:30", "t1530_b", "t1530_a", 1530),
        ("16:00", "t1600_b", "t1600_a", 1600),
        ("18:00", "t1800_b", "t1800_a", 1800),
    ]
    sub300 = r1_deliv.filter(pl.col("dam_chg_1d").abs() >= 300)
    for lbl, eb, ea, eh in entry_specs:
        tr = simulate_s1(sub300, "dam_chg_1d", eb, ea, "p1_close_b", "p1_close_a", "d_p1", eh, 2330, "taker")
        s = summarize_trades(tr)
        md.append(
            f"| {lbl} | {s['n']} | {fmt_rs(s['net_rs'])} | {s['avg_mwh']:+.2f} | {s['med_sprd_mwh']:.1f} | "
            f"{s['wr']:.1f}% | {s['pf']:.2f} | {s['t_stat']:+.2f} | {s['sharpe']:+.2f} | {fmt_rs_plain(s['max_dd_rs'])} |"
        )
    md.append("\n#### (b) Entry `T(t) → Close(t)` Same-Day Check (`dam_taker`)\n")
    md.append("| Entry Time (IST) | n | Net ₹ | Avg ₹/MWh | WR% | PF | t-stat | Trade Sh |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lbl, eb, ea, eh in entry_specs:
        tr = simulate_s1(sub300, "dam_chg_1d", eb, ea, "close_b", "close_a", "date", eh, 2330, "taker")
        s = summarize_trades(tr)
        md.append(
            f"| {lbl} | {s['n']} | {fmt_rs(s['net_rs'])} | {s['avg_mwh']:+.2f} | {s['wr']:.1f}% | {s['pf']:.2f} | {s['t_stat']:+.2f} | {s['sharpe']:+.2f} |"
        )
    md.append("")

    # 1.3 Exit-time sweep
    md.append("### 1.3 Exit-Time Sweep (Entry `14:00(t)`, `|Δ1d| >= 300`, `dam_taker`)\n")
    md.append("| Exit Time | n | Net ₹ | Avg ₹/MWh | Gross ₹ | Sprd ₹ | Fee ₹ | WR% | PF | t-stat | Trade Sh | MaxDD ₹ | Calmar |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    exit_specs = [
        ("Close(t)",   "close_b",    "close_a",    "date", 2330),
        ("Open(t+1)",  "p1_open_b",  "p1_open_a",  "d_p1", 930),
        ("14:00(t+1)", "p1_t1400_b", "p1_t1400_a", "d_p1", 1400),
        ("Close(t+1)", "p1_close_b", "p1_close_a", "d_p1", 2330),
        ("Close(t+2)", "p2_close_b", "p2_close_a", "d_p2", 2330),
        ("Close(t+3)", "p3_close_b", "p3_close_a", "d_p3", 2330),
    ]
    for lbl, xb, xa, xdc, xh in exit_specs:
        tr = simulate_s1(sub300, "dam_chg_1d", "t1400_b", "t1400_a", xb, xa, xdc, 1400, xh, "taker")
        s = summarize_trades(tr)
        md.append(
            f"| {lbl} | {s['n']} | {fmt_rs(s['net_rs'])} | {s['avg_mwh']:+.2f} | {fmt_rs(s['gross_rs'])} | "
            f"{fmt_rs_plain(s['sprd_rs'])} | {fmt_rs_plain(s['fee_rs'])} | {s['wr']:.1f}% | {s['pf']:.2f} | "
            f"{s['t_stat']:+.2f} | {s['sharpe']:+.2f} | {fmt_rs_plain(s['max_dd_rs'])} | {s['calmar']:+.2f} |"
        )
    md.append("")

    # 1.4 Slippage torture test
    md.append("### 1.4 Slippage Torture Test (Extra ₹/MWh *per leg* on top of real L1 Bid/Ask + exact fees)\n")
    md.append("| Extra Slip / Leg | Extra RT Cost / Lot | `dam_taker` Net ₹ | `dam` Avg/MWh | `dam` PF | `dam` Sh | `dam` MaxDD | `combo_taker` Net ₹ | `combo` Avg/MWh | `combo` PF | `combo` Sh | `combo` MaxDD |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for slip in [0.0, 1.0, 2.0, 3.0, 5.0]:
        td = summarize_trades(simulate_s1(sub300, "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker", slip))
        tc = summarize_trades(simulate_s1(r1_combo.filter(pl.col("dam_chg_1d").abs() >= 300), "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker", slip))
        md.append(
            f"| +{slip:.0f} ₹/MWh | ₹{2*slip*LOT_MWH:,.0f} | **{fmt_rs(td['net_rs'])}** | {td['avg_mwh']:+.2f} | {td['pf']:.2f} | {td['sharpe']:+.2f} | {fmt_rs_plain(td['max_dd_rs'])} | "
            f"**{fmt_rs(tc['net_rs'])}** | {tc['avg_mwh']:+.2f} | {tc['pf']:.2f} | {tc['sharpe']:+.2f} | {fmt_rs_plain(tc['max_dd_rs'])} |"
        )
    be_dam = base_dam_s["avg_mwh"] / 2.0
    be_combo = base_combo_s["avg_mwh"] / 2.0
    md.append(f"\n- Approx break-even extra slippage *per leg*: **`dam_taker` ≈ +{be_dam:.1f} ₹/MWh** (₹{be_dam*100:,.0f}/lot RT), **`combo_taker` ≈ +{be_combo:.1f} ₹/MWh** (₹{be_combo*100:,.0f}/lot RT).\n")

    # 1.5 Quarterly stability
    md.append("### 1.5 Quarterly Stability (`2025-Q3` → `2026-Q4`)\n")
    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    md.append("| Quarter | `dam_taker` n | `dam` Net ₹ | `dam` Avg/MWh | `dam` WR% | `dam` PF | `combo_taker` n | `combo` Net ₹ | `combo` Avg/MWh | `combo` WR% | `combo` PF |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for q in qtrs:
        sd = summarize_trades([t for t in base_dam_trades if t["qtr"] == q], span_override_yrs=0.25)
        sc = summarize_trades([t for t in base_combo_trades if t["qtr"] == q], span_override_yrs=0.25)
        md.append(
            f"| {q} | {sd['n']} | {fmt_rs(sd['net_rs'])} | {sd['avg_mwh']:+.1f} | {sd['wr']:.1f}% | {sd['pf']:.2f} | "
            f"{sc['n']} | {fmt_rs(sc['net_rs'])} | {sc['avg_mwh']:+.1f} | {sc['wr']:.1f}% | {sc['pf']:.2f} |"
        )
    md.append("")

    # 1.6 10,000-trial JAX permutation & bootstrap tests
    md.append("### 1.6 Statistical Significance — 10,000-Trial JAX Sign-Permutation & Bootstrap Tests\n")
    p_dam = jax_perm_and_boot(base_dam_trades, n_trials=10_000, seed=101)
    p_combo = jax_perm_and_boot(base_combo_trades, n_trials=10_000, seed=202)
    md.append("| Metric | `dam_taker` (`|Δ1d|≥300`) | `combo_taker` (`|Δ1d|≥300` + `prev_day`) |")
    md.append("|---|---:|---:|")
    md.append(f"| Trades (`n`) | {p_dam['n']} | {p_combo['n']} |")
    md.append(f"| Observed Mean Net (₹/trade) | {fmt_rs(p_dam['obs_mean_rs'])} | {fmt_rs(p_combo['obs_mean_rs'])} |")
    md.append(f"| Observed Total Net ₹ | {fmt_rs(p_dam['obs_tot_rs'])} | {fmt_rs(p_combo['obs_tot_rs'])} |")
    md.append(f"| Sign-perm p-value (1-sided, `H0: E[net]=0`) | **{p_dam['p_net_1s']:.4f}** | **{p_combo['p_net_1s']:.4f}** |")
    md.append(f"| Sign-perm p-value (2-sided, `H0: E[net]=0`) | {p_dam['p_net_2s']:.4f} | {p_combo['p_net_2s']:.4f} |")
    md.append(f"| Random-direction null mean (pays real sprd+fee) | {fmt_rs(p_dam['null_dir_mean_rs'])} | {fmt_rs(p_combo['null_dir_mean_rs'])} |")
    md.append(f"| Random-direction p-value (1-sided, zero α) | **{p_dam['p_dir_1s']:.4f}** | **{p_combo['p_dir_1s']:.4f}** |")
    md.append(f"| Boot 95% CI Mean Net ₹/trade | [{fmt_rs(p_dam['boot_mean_lo'])}, {fmt_rs(p_dam['boot_mean_hi'])}] | [{fmt_rs(p_combo['boot_mean_lo'])}, {fmt_rs(p_combo['boot_mean_hi'])}] |")
    md.append(f"| Boot 95% CI Total Net ₹ | [{fmt_rs(p_dam['boot_tot_lo'])}, {fmt_rs(p_dam['boot_tot_hi'])}] | [{fmt_rs(p_combo['boot_tot_lo'])}, {fmt_rs(p_combo['boot_tot_hi'])}] |")
    md.append(f"| Boot 95% CI Trade Sharpe | [{p_dam['boot_sh_lo']:+.2f}, {p_dam['boot_sh_hi']:+.2f}] (med {p_dam['boot_sh_med']:+.2f}) | [{p_combo['boot_sh_lo']:+.2f}, {p_combo['boot_sh_hi']:+.2f}] (med {p_combo['boot_sh_med']:+.2f}) |")
    md.append(f"| Boot P(mean > 0) | {p_dam['boot_prob_pos']:.1f}% | {p_combo['boot_prob_pos']:.1f}% |")
    md.append("")

    # 1.7 Long-only vs Short-only + unconditional market drift benchmark
    md.append("### 1.7 Long-Only vs Short-Only Breakdown (Bull-Market Beta Check)\n")
    # Unconditional delivery-month 14:00(t) -> Close(t+1) mid move
    unc = r1_deliv.filter(pl.col("t1400_b").is_finite() & pl.col("p1_close_b").is_finite())
    unc_mv = (0.5 * (unc["p1_close_b"] + unc["p1_close_a"]) - 0.5 * (unc["t1400_b"] + unc["t1400_a"])).to_numpy()
    md.append(f"- Unconditional Rank 1 delivery-month `14:00(t) → Close(t+1)` mid change: **{unc_mv.mean():+.2f} ₹/MWh** (t={t_stat_arr(unc_mv):+.2f}, n={len(unc_mv)}, % up={np.mean(unc_mv>0)*100:.1f}%).\n")
    md.append("| Strategy / Side | n | Net ₹ | Avg ₹/MWh | Gross ₹ | WR% | PF | t-stat | Trade Sh | MaxDD ₹ |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, trs in [
        ("`dam_taker` ALL", base_dam_trades),
        ("`dam_taker` LONG only", [t for t in base_dam_trades if t["side"] > 0]),
        ("`dam_taker` SHORT only", [t for t in base_dam_trades if t["side"] < 0]),
        ("`combo_taker` ALL", base_combo_trades),
        ("`combo_taker` LONG only", [t for t in base_combo_trades if t["side"] > 0]),
        ("`combo_taker` SHORT only", [t for t in base_combo_trades if t["side"] < 0]),
    ]:
        s = summarize_trades(trs)
        md.append(
            f"| {name} | {s['n']} | **{fmt_rs(s['net_rs'])}** | {s['avg_mwh']:+.2f} | {fmt_rs(s['gross_rs'])} | "
            f"{s['wr']:.1f}% | {s['pf']:.2f} | {s['t_stat']:+.2f} | {s['sharpe']:+.2f} | {fmt_rs_plain(s['max_dd_rs'])} |"
        )
    md.append("")

    # 1.8 DTE filtering
    md.append("### 1.8 DTE Filtering (`dam_taker`, `|Δ1d| >= 300`, `14:00(t) → Close(t+1)`)\n")
    md.append("| DTE Filter | n | Net ₹ | Avg ₹/MWh | Med Sprd | WR% | PF | t-stat | Trade Sh | MaxDD ₹ | Calmar |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    dte_filters = [
        ("ALL DTE",                pl.lit(True)),
        ("Exclude `DTE 0–2`",      pl.col("dte") >= 3),
        ("Exclude `DTE 25+`",      pl.col("dte") < 25),
        ("Exclude `0–2` & `25+`",  (pl.col("dte") >= 3) & (pl.col("dte") < 25)),
        ("Bucket `DTE 0–2`",       pl.col("dte") <= 2),
        ("Bucket `DTE 3–7`",       (pl.col("dte") >= 3) & (pl.col("dte") <= 7)),
        ("Bucket `DTE 8–14`",      (pl.col("dte") >= 8) & (pl.col("dte") <= 14)),
        ("Bucket `DTE 15–24`",     (pl.col("dte") >= 15) & (pl.col("dte") <= 24)),
        ("Bucket `DTE 25+`",       pl.col("dte") >= 25),
    ]
    for lbl, expr in dte_filters:
        tr = simulate_s1(sub300.filter(expr), "dam_chg_1d", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
        s = summarize_trades(tr)
        md.append(
            f"| {lbl} | {s['n']} | {fmt_rs(s['net_rs'])} | {s['avg_mwh']:+.2f} | {s['med_sprd_mwh']:.1f} | "
            f"{s['wr']:.1f}% | {s['pf']:.2f} | {s['t_stat']:+.2f} | {s['sharpe']:+.2f} | {fmt_rs_plain(s['max_dd_rs'])} | {s['calmar']:+.2f} |"
        )
    md.append("")

    # 1.9 Leave-One-Month-Out concentration check
    md.append("### 1.9 Month Concentration & Leave-One-Month-Out (LOMO) Check\n")
    for lbl, trs in [("`dam_taker`", base_dam_trades), ("`combo_taker`", base_combo_trades)]:
        mo_map: dict[str, float] = {}
        for t in trs:
            mo_map[t["ym"]] = mo_map.get(t["ym"], 0.0) + t["net_rs"]
        best_ym = max(mo_map, key=mo_map.get)
        worst_ym = min(mo_map, key=mo_map.get)
        tot = sum(mo_map.values())
        ex_best = tot - mo_map[best_ym]
        md.append(
            f"- **{lbl}**: Total **{fmt_rs(tot)}** | Best month: `{best_ym}` ({fmt_rs(mo_map[best_ym])}) | "
            f"Ex-best month: **{fmt_rs(ex_best)}** ({ex_best/tot*100:.1f}% retained) | "
            f"Worst month: `{worst_ym}` ({fmt_rs(mo_map[worst_ym])}) | Pos months: **{sum(v>0 for v in mo_map.values())}/{len(mo_map)}**."
        )
    md.append("")

    # =========================================================================
    # SECTION 2: STRATEGY 4 — CALENDAR SPREAD
    # =========================================================================
    print("Running Strategy 4 (M+1 - M calendar spread & roll behavior)...")
    md.extend(run_section2_calendar_spread(panel, dam_daily))

    # =========================================================================
    # SECTION 3: STRATEGY 5 — DAY-OF-WEEK / OVERNIGHT / EXPIRY WEEK
    # =========================================================================
    print("Running Strategy 5 (Day-of-Week / Overnight / Weekend / DTE 0-3)...")
    md.extend(run_section3_dow_and_overnight(r1))

    # =========================================================================
    # SECTION 4: STRATEGY 6 — DAILY-MTM MULTI-STRATEGY PORTFOLIO (2025-08 -> 2026-11)
    # =========================================================================
    print("Running Strategy 6 (Daily-MTM Portfolio 2025-08 -> 2026-11)...")
    md.append("## 4. Strategy 6 Candidate — Multi-Strategy Daily-MTM Portfolio (`2025-08` → `2026-11`)\n")

    # Build close_mid lookup for Strategy 1 daily MTM
    close_mid_map = {
        (row["ticker"], row["date"]): float(row["close_mid"])
        for row in r1.select("ticker", "date", "close_mid").iter_rows(named=True)
        if row["close_mid"] is not None and np.isfinite(row["close_mid"])
    }

    # Filter S1 trades strictly to completed months 2025-08 -> 2026-11
    s1_dam_tr_p = [t for t in base_dam_trades if COMP_START_YM <= t["entry_date"].strftime("%Y-%m") <= COMP_END_YM and COMP_START_YM <= t["exit_date"].strftime("%Y-%m") <= COMP_END_YM]
    s1_combo_tr_p = [t for t in base_combo_trades if COMP_START_YM <= t["entry_date"].strftime("%Y-%m") <= COMP_END_YM and COMP_START_YM <= t["exit_date"].strftime("%Y-%m") <= COMP_END_YM]

    s1_dam_daily, s1_dam_side = trades_to_daily_mtm(s1_dam_tr_p, close_mid_map)
    s1_combo_daily, s1_combo_side = trades_to_daily_mtm(s1_combo_tr_p, close_mid_map)
    s3_d5_daily, s3_d5_tr, s3_d5_side = run_strategy3_daily_mtm(dam_daily, mcx_daily, entry_day=5, window=14)
    s3_d1_daily, s3_d1_tr, s3_d1_side = run_strategy3_daily_mtm(dam_daily, mcx_daily, entry_day=1, window=14)

    # Common date index: all MCX trading dates + S3 month-end settlement dates in 2025-08..2026-11
    all_dates = sorted(
        set(s3_d5_daily.keys())
        | set(s1_dam_daily.keys())
        | set(s1_combo_daily.keys())
    )
    v_dam = np.array([s1_dam_daily.get(d, 0.0) for d in all_dates], dtype=np.float64)
    v_cmb = np.array([s1_combo_daily.get(d, 0.0) for d in all_dates], dtype=np.float64)
    v_s3 = np.array([s3_d5_daily.get(d, 0.0) for d in all_dates], dtype=np.float64)
    v_s3d1 = np.array([s3_d1_daily.get(d, 0.0) for d in all_dates], dtype=np.float64)

    # Exact reconciliation checks!
    assert abs(v_dam.sum() - sum(t["net_rs"] for t in s1_dam_tr_p)) < 1e-3
    assert abs(v_cmb.sum() - sum(t["net_rs"] for t in s1_combo_tr_p)) < 1e-3
    assert abs(v_s3.sum() - sum(t["net_rs"] for t in s3_d5_tr)) < 1e-3

    # Average 20% SPAN+ELM margin per lot in 2025-08..2026-11
    avg_px_1lot = float(
        mcx_daily.filter(
            (pl.col("contract_rank") == 1)
            & (pl.col("date").dt.strftime("%Y-%m") >= COMP_START_YM)
            & (pl.col("date").dt.strftime("%Y-%m") <= COMP_END_YM)
        )["close"].mean()
    )
    margin_1lot = 0.20 * avg_px_1lot * LOT_MWH

    # Correlation matrices (daily + monthly)
    md.append(f"- Common daily-MTM grid: **{len(all_dates)}** dates (`{all_dates[0]}` → `{all_dates[-1]}`, 16 completed months, includes month-end DDR settlement dates).")
    md.append(f"- Average Rank 1 close price: **₹{avg_px_1lot:,.1f}/MWh** → est. 20% margin = **₹{margin_1lot:,.0f}/lot** (2-lot unnetted gross = ₹{2*margin_1lot:,.0f}).\n")

    corr_d = np.corrcoef(np.vstack([v_dam, v_cmb, v_s3, v_s3d1]))
    labels_c = ["S1-DAM", "S1-Combo", "S3 (D5/14d)", "S3 (D1/14d)"]
    md.append("### 4.1 Daily-MTM Return Correlation Matrix\n")
    md.append("| | " + " | ".join(labels_c) + " |")
    md.append("|---|" + "|".join(["---:"] * len(labels_c)) + "|")
    for i, lbl in enumerate(labels_c):
        vals = " | ".join(f"{corr_d[i, j]:+.3f}" for j in range(len(labels_c)))
        md.append(f"| **{lbl}** | {vals} |")
    md.append("")

    # Also correlation on days where S1 actually has a position
    act_dam = v_dam != 0
    act_cmb = v_cmb != 0
    corr_dam_s3_act = float(np.corrcoef(v_dam[act_dam], v_s3[act_dam])[0, 1])
    corr_cmb_s3_act = float(np.corrcoef(v_cmb[act_cmb], v_s3[act_cmb])[0, 1])

    # Internal crossing / netting frequency
    agree_dam = sum(1 for d in all_dates if s1_dam_side.get(d, 0) != 0 and s1_dam_side.get(d, 0) == s3_d5_side.get(d, 0))
    oppose_dam = sum(1 for d in all_dates if s1_dam_side.get(d, 0) != 0 and s1_dam_side.get(d, 0) == -s3_d5_side.get(d, 0))
    agree_cmb = sum(1 for d in all_dates if s1_combo_side.get(d, 0) != 0 and s1_combo_side.get(d, 0) == s3_d5_side.get(d, 0))
    oppose_cmb = sum(1 for d in all_dates if s1_combo_side.get(d, 0) != 0 and s1_combo_side.get(d, 0) == -s3_d5_side.get(d, 0))

    md.append(
        f"- On **S1-active days only**: `corr(S1-DAM, S3 D5/14d)` = **{corr_dam_s3_act:+.3f}** (n={int(act_dam.sum())} days; agree {agree_dam}d / **oppose {oppose_dam}d**) | "
        f"`corr(S1-Combo, S3 D5/14d)` = **{corr_cmb_s3_act:+.3f}** (n={int(act_cmb.sum())} days; agree {agree_cmb}d / **oppose {oppose_cmb}d**)."
    )
    md.append(
        "- *Practical note:* when S1 and S3 oppose on the same front-month contract, a single account nets to **0 lots** (freeing margin and allowing internal crossing to save spread+fees!).\n"
    )

    # Monthly correlation
    comp_yms = [f"{y:04d}-{m:02d}" for y, m in (
        [(2025, m) for m in range(8, 13)] + [(2026, m) for m in range(1, 12)]
    )]
    def to_monthly_arr(pnl_arr: np.ndarray) -> np.ndarray:
        mp = {ym: 0.0 for ym in comp_yms}
        for d, v in zip(all_dates, pnl_arr):
            ym = d.strftime("%Y-%m")
            if ym in mp:
                mp[ym] += float(v)
        return np.array([mp[ym] for ym in comp_yms], dtype=np.float64)

    m_dam, m_cmb, m_s3, m_s3d1 = map(to_monthly_arr, (v_dam, v_cmb, v_s3, v_s3d1))
    corr_m = np.corrcoef(np.vstack([m_dam, m_cmb, m_s3, m_s3d1]))
    md.append("### 4.2 Monthly PnL Correlation Matrix (`n = 16` months)\n")
    md.append("| | " + " | ".join(labels_c) + " |")
    md.append("|---|" + "|".join(["---:"] * len(labels_c)) + "|")
    for i, lbl in enumerate(labels_c):
        vals = " | ".join(f"{corr_m[i, j]:+.3f}" for j in range(len(labels_c)))
        md.append(f"| **{lbl}** | {vals} |")
    md.append("")

    # Portfolio variants (standalone + combined 1-lot-each + vol-scaled + asymmetric)
    sd_dam = float(v_dam.std(ddof=1))
    sd_cmb = float(v_cmb.std(ddof=1))
    sd_s3 = float(v_s3.std(ddof=1))
    # Vol-scaled (diagnostic, scaled to match S3's daily vol per leg, total ~2 lots eq. budget)
    k_dam_vs = sd_s3 / (sd_dam + 1e-12)
    k_cmb_vs = sd_s3 / (sd_cmb + 1e-12)

    portfolios = [
        ("S1-DAM (1 lot)",                       v_dam,                           margin_1lot),
        ("S1-Combo (1 lot)",                     v_cmb,                           margin_1lot),
        ("S3 D5/14d (1 lot)",                    v_s3,                            margin_1lot),
        ("S3 D1/14d (1 lot, ref)",               v_s3d1,                          margin_1lot),
        ("**S1-DAM (1) + S3 D5/14d (1)**",       v_dam + v_s3,                    2.0 * margin_1lot),
        ("**S1-Combo (1) + S3 D5/14d (1)**",     v_cmb + v_s3,                    2.0 * margin_1lot),
        ("Asym: 2×S1-DAM + 1×S3 D5/14d",         2.0 * v_dam + v_s3,              3.0 * margin_1lot),
        ("Asym: 2×S1-Combo + 1×S3 D5/14d",       2.0 * v_cmb + v_s3,              3.0 * margin_1lot),
        (f"Vol-Matched ({k_dam_vs:.2f}×DAM+1×S3)*", k_dam_vs * v_dam + v_s3,      (k_dam_vs + 1.0) * margin_1lot),
        (f"Vol-Matched ({k_cmb_vs:.2f}×Cmb+1×S3)*", k_cmb_vs * v_cmb + v_s3,      (k_cmb_vs + 1.0) * margin_1lot),
    ]

    md.append("### 4.3 Standalone & Combined Daily-MTM Portfolio Metrics (`2025-08` → `2026-11`)\n")
    md.append("| Portfolio | Total Net ₹ | Daily SD | Sharpe | Sortino | Mo Sh | Calmar | Max Daily DD | Worst Day | Best Mo | Worst Mo | Pos Mo | Margin (20%) | Ann ROC% |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    p_stats_map: dict[str, dict] = {}
    for name, arr, marg in portfolios:
        st = daily_series_stats(all_dates, arr, marg)
        p_stats_map[name] = st
        md.append(
            f"| {name} | **{fmt_rs(st['total_rs'])}** | ₹{st['daily_sd_rs']:,.0f} | **{st['sharpe']:+.2f}** | "
            f"{st['sortino']:+.2f} | {st['mo_sharpe']:+.2f} | {st['calmar']:+.2f} | {fmt_rs_plain(st['max_dd_rs'])} | "
            f"{fmt_rs(st['worst_day_rs'])} ({st['worst_day_date'][5:]}) | {fmt_rs(st['best_mo_rs'])} ({st['best_mo_ym'][2:]}) | "
            f"{fmt_rs(st['worst_mo_rs'])} ({st['worst_mo_ym'][2:]}) | {st['pos_months']}/{st['n_months']} | "
            f"₹{marg:,.0f} | {st['ann_roc_pct']:+.1f}% |"
        )
    md.append(
        f"\n*\\*Vol-Matched weights use full-sample daily volatility diagnostic (`sd_S3/sd_DAM = {k_dam_vs:.2f}`, `sd_S3/sd_Combo = {k_cmb_vs:.2f}`) — illustrative risk-parity upper bound, not executable in fractional lots.*\n"
    )

    # Monthly PnL breakdown table
    md.append("### 4.4 Monthly Daily-MTM Net PnL Breakdown (₹, 1 Lot = 50 MWh)\n")
    md.append("| Month | S1-DAM (1) | S1-Combo (1) | S3 D5/14d (1) | **DAM+S3 (1+1)** | **Combo+S3 (1+1)** |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for i, ym in enumerate(comp_yms):
        md.append(
            f"| `{ym}` | {fmt_rs(m_dam[i])} | {fmt_rs(m_cmb[i])} | {fmt_rs(m_s3[i])} | "
            f"**{fmt_rs(m_dam[i] + m_s3[i])}** | **{fmt_rs(m_cmb[i] + m_s3[i])}** |"
        )
    md.append(
        f"| **TOTAL** | **{fmt_rs(m_dam.sum())}** | **{fmt_rs(m_cmb.sum())}** | **{fmt_rs(m_s3.sum())}** | "
        f"**{fmt_rs((m_dam + m_s3).sum())}** | **{fmt_rs((m_cmb + m_s3).sum())}** |"
    )
    md.append("")

    # Save report
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_MD} ({OUT_MD.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
