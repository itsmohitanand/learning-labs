"""MorningPulse execution overlay: judge the forecast against an exponentially weighted DAM anchor (no retraining).

MorningPulse forecasts y = DAM(t+1) - DAM(t) (mu, predictive quantiles p10..p90, sd). The MCX price is a level anchored
on recent DAMs, weekend lows included, so the overlay trades
    s = mu + alpha * c,   c = DAM(t) - EW_h(DAM up to t)        (all known at 09:30 on t; DAM(t) is published on t-1)
i.e. the forecast DAM(t+1) versus the EW anchor (alpha = 1) instead of versus DAM(t) (alpha = 0 = today's rule).
P(win) for s comes from MorningPulse's own predictive distribution: P(y > -alpha*c) for a long, P(y < -alpha*c) for a short
(quantiles interpolated; normal tails beyond p10/p90). Entry rule unchanged: |s| * P >= 190. Same production backtest
(real bid/ask at 10:00, 10:00 re-check extend/exit, DDR on expiry, exact fees).

  uv run python -m analysis.scripts.mp_ew_anchor
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy.stats import norm

from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy.morning_pulse import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

OOF = MCX_CACHE_DIR / "ablation_re" / "oof_baseline_53.parquet"
QS = [("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90)]


def cdf(x: np.ndarray, oof: pl.DataFrame) -> np.ndarray:
    """Predictive P(y <= x) per row: linear between the quantiles, normal tails (mean mu, sd) outside p10..p90."""
    q = np.column_stack([oof[c].to_numpy() for c, _ in QS]); lv = np.array([p for _, p in QS])
    mu, sd = oof["mu"].to_numpy(), oof["sd"].to_numpy()
    out = np.empty(len(x))
    for i in range(len(x)):
        if q[i, 0] <= x[i] <= q[i, -1]:
            out[i] = np.interp(x[i], q[i], lv)
        else:
            z = norm.cdf((x[i] - mu[i]) / sd[i])
            out[i] = min(z, 0.10) if x[i] < q[i, 0] else max(z, 0.90)
    return out


def overlay(oof: pl.DataFrame, c: np.ndarray, alpha: float) -> pl.DataFrame:
    shift = alpha * np.nan_to_num(c)
    s = oof["mu"].to_numpy() + shift
    p_up = 1 - cdf(-shift, oof)  # P(y + shift > 0)
    p = np.where(s > 0, p_up, 1 - p_up)
    return oof.select("date", "sd").with_columns(pl.Series("mu", s), pl.Series("p_win", p))


def summarize(name: str, bt: dict) -> dict:
    t = pl.DataFrame(bt["trades"]).with_columns(pl.col("entry_date").dt.strftime("%a").alias("dow"))
    q = t.group_by("qtr").agg(pl.col("pnl_rs").sum())["pnl_rs"].to_numpy()
    eq = np.cumsum(t.sort("exit_date")["pnl_rs"].to_numpy()); dd = (eq - np.maximum.accumulate(eq)).min()
    by = {d: t.filter(pl.col("dow") == d) for d in ("Mon", "Tue", "Wed", "Thu", "Fri")}
    pnl = t["pnl_rs"].to_numpy()
    tt = pnl.mean() / (pnl.std(ddof=1) / math.sqrt(len(pnl)))
    print(f"{name:<26} trades {t.height:>3}  ₹{pnl.sum():>9,.0f}  t {tt:+.2f}  pos Q {np.sum(q > 0)}/{len(q)}  maxDD ₹{dd:>8,.0f} | "
          + "  ".join(f"{d} {s.height}:{s['pnl_rs'].sum() / 1000:+.0f}k({(s['side'] > 0).sum()}L)" for d, s in by.items()))
    return {"name": name, "total": pnl.sum(), "mon": by["Mon"]["pnl_rs"].sum(), "tue": by["Tue"]["pnl_rs"].sum()}


def main() -> None:
    oof = pl.read_parquet(OOF).sort("date")
    iex = load_iex_bundle(IEX_DIR)
    dam = iex["dam_daily"].select("date", "mcp_rs_mwh").sort("date")
    mcx = load_mcx_rank1_panel(TICK_DIR)
    ddr = compute_monthly_ddr_map(iex["dam_daily"])
    strat = MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0))
    print(f"OOF {oof.height} days; MCX panel {mcx['date'].min()} -> {mcx['date'].max()}\n")
    base = run_backtest(mcx, oof.select("date", "mu", "sd", "p_win"), strat, ddr_map=ddr)
    summarize("baseline (today's rule)", base)
    # sanity: the overlay machinery with alpha = 0 (P(win) recomputed from quantiles)
    summarize("alpha 0 (recomputed P)", run_backtest(mcx, overlay(oof, np.zeros(oof.height), 0.0), strat, ddr_map=ddr))
    for h in (1, 2, 3, 5, 7, 14):
        a = 1 - 0.5 ** (1 / h)
        ew = dam.with_columns(pl.col("mcp_rs_mwh").ewm_mean(alpha=a, adjust=True).alias("ew"))
        j = oof.select("date").join(ew, on="date", how="left")
        c = (j["mcp_rs_mwh"] - j["ew"]).to_numpy()  # DAM(t) - EW incl. DAM(t): both known at 09:30 on t
        for alpha in (0.5, 1.0):
            summarize(f"EW half-life {h:>2}d, a={alpha}", run_backtest(mcx, overlay(oof, c, alpha), strat, ddr_map=ddr))


if __name__ == "__main__":
    main()
