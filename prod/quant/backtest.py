"""Real L1 Bid/Ask MCX ELECDMBL backtester with exact fees, daily-MTM, and 10k JAX sign-perm."""

from __future__ import annotations

import datetime as dt

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

from prod.quant.strategy import MorningPulseStrategy
from prod.quant.validation import qtr_label
from prod.tech.config import CONTRACT
from prod.tech.costs import exact_leg_fees_rs, exact_rt_fee_rs


def jax_sign_perm_pvalue(pnls: np.ndarray, n_trials: int = 10_000, seed: int = 2026) -> float:
    """Two-sided? One-sided upper-tail sign-flip permutation p-value (exact H0: E[pnl]=0)."""
    if len(pnls) < 5:
        return 1.0
    a = jnp.asarray(pnls, dtype=jnp.float32)
    obs = float(jnp.sum(a))
    flips = jax.random.choice(jax.random.PRNGKey(seed), jnp.array([-1.0, 1.0], dtype=jnp.float32), shape=(n_trials, len(pnls)))
    return round(float(jnp.mean(jnp.sum(flips * a[None, :], axis=1) >= obs)), 4)


def run_backtest(
    mcx_panel: pl.DataFrame,
    predictions: pl.DataFrame,
    strategy: MorningPulseStrategy,
    *,
    ddr_map: dict[tuple[int, int], float] | None = None,
) -> dict:
    """Simulate real L1 Bid/Ask execution (`10:00 IST -> Close(t+1)`, same-contract, daily-MTM).

    If `ddr_map` is provided, trades whose exit day `d_p1` lands on expiry (no evening close)
    settle at the exact monthly DDR instead of being silently dropped.
    """
    mj = mcx_panel.join(
        predictions.select(["date", "mu", "sd", "p_win"]),
        on="date",
        how="inner",
    ).sort("date")

    trades: list[dict] = []
    last_exit = dt.date(1900, 1, 1)
    lots = strategy.config.lots
    lot_mwh = CONTRACT.lot_mwh * lots

    for r in mj.iter_rows(named=True):
        if r["d_p1"] is None:
            continue
        is_flat = r["date"] > last_exit
        dec = strategy.evaluate_day(
            mu=float(r["mu"]),
            sd=float(r["sd"]),
            p_win=float(r["p_win"]),
            in_delivery_month=bool(r["in_deliv"]),
            is_flat=is_flat,
        )
        if dec.side == 0:
            continue
        if r["b10"] is None or r["a10"] is None or not (np.isfinite(r["b10"]) and np.isfinite(r["a10"])):
            continue
        ep = float(r["a10"] if dec.side > 0 else r["b10"])
        if r["p1_cb"] is not None and r["p1_ca"] is not None and np.isfinite(r["p1_cb"]) and np.isfinite(r["p1_ca"]):
            xp = float(r["p1_cb"] if dec.side > 0 else r["p1_ca"])
        elif ddr_map is not None and r["d_p1"] == r["expiry"]:
            ddr_val = ddr_map.get((r["expiry"].year, r["expiry"].month))
            if ddr_val is None or not np.isfinite(ddr_val):
                continue
            xp = float(ddr_val)
        else:
            continue
        rt_fee = exact_rt_fee_rs(ep if dec.side > 0 else xp, xp if dec.side > 0 else ep, lots=lots)
        pnl = dec.side * (xp - ep) * lot_mwh - rt_fee
        trades.append({
            "entry_date": r["date"],
            "exit_date": r["d_p1"],
            "ticker": r["ticker"],
            "side": dec.side,
            "entry_px": ep,
            "exit_px": xp,
            "fee_rs": rt_fee,
            "pnl_rs": pnl,
            "mu": float(r["mu"]),
            "sd": float(r["sd"]),
            "p_win": float(r["p_win"]),
            "qtr": qtr_label(r["date"]),
        })
        last_exit = r["d_p1"]

    # Exact daily MTM across full MCX calendar
    trading_dates = sorted(mcx_panel["date"].unique().to_list())
    close_mid_map = {
        (r["ticker"], r["date"]): float(r["close_mid"])
        for r in mcx_panel.iter_rows(named=True)
        if r["close_mid"] is not None and np.isfinite(r["close_mid"])
    }
    daily_map: dict[dt.date, float] = {}
    for tr in trades:
        ed, xd, tkr, side = tr["entry_date"], tr["exit_date"], tr["ticker"], tr["side"]
        e_px, x_px = tr["entry_px"], tr["exit_px"]
        e_fee, x_fee = exact_leg_fees_rs(e_px, x_px, side, lots=lots)
        mk = close_mid_map.get((tkr, ed), e_px)
        if not np.isfinite(mk):
            mk = e_px
        daily_map[ed] = daily_map.get(ed, 0.0) + side * (mk - e_px) * lot_mwh - e_fee
        daily_map[xd] = daily_map.get(xd, 0.0) + side * (x_px - mk) * lot_mwh - x_fee

    daily_vals = np.array([daily_map.get(d, 0.0) for d in trading_dates], dtype=np.float64)
    cum = np.cumsum(daily_vals)
    peaks = np.maximum.accumulate(np.maximum(0.0, cum))
    dd = cum - peaks

    pnls = np.array([tr["pnl_rs"] for tr in trades], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = -pnls[pnls <= 0]
    d_sd = float(np.std(daily_vals, ddof=1)) if len(daily_vals) > 1 else 0.0
    d_sh = float(np.mean(daily_vals) / d_sd * np.sqrt(252.0)) if d_sd > 0 else 0.0
    t_sd = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0
    t_stat = float(np.mean(pnls) / (t_sd / np.sqrt(len(pnls)))) if t_sd > 0 else 0.0

    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    q_mtm = {q: 0.0 for q in qtrs}
    for d, v in zip(trading_dates, daily_vals):
        ql = qtr_label(d)
        if ql in q_mtm:
            q_mtm[ql] += float(v)

    last_d = trading_dates[-1]
    l6m = float(sum(v for d, v in zip(trading_dates, daily_vals) if d > last_d - dt.timedelta(days=182)))
    l3m = float(sum(v for d, v in zip(trading_dates, daily_vals) if d > last_d - dt.timedelta(days=91)))

    return {
        "strategy_id": strategy.config.strategy_id,
        "rule_mode": strategy.config.rule_mode,
        "threshold": strategy.config.threshold,
        "n_trades": len(trades),
        "net_rs": round(float(cum[-1]), 0),
        "daily_sharpe": round(d_sh, 2),
        "max_dd_mtm_rs": round(float(dd.min()), 0),
        "wr_pct": round(float(np.mean(pnls > 0) * 100.0), 1) if len(pnls) else 0.0,
        "pf": round(float(wins.sum() / (losses.sum() + 1e-9)), 2) if len(losses) else 99.0,
        "t_stat": round(t_stat, 2),
        "pos_q": int(sum(1 for q in qtrs if q_mtm[q] > 0)),
        "l6m_mtm_rs": round(l6m, 0),
        "l3m_mtm_rs": round(l3m, 0),
        "p_sign": jax_sign_perm_pvalue(pnls),
        "quarterly_mtm": {q: round(v, 0) for q, v in q_mtm.items()},
        "trades": trades,
    }
