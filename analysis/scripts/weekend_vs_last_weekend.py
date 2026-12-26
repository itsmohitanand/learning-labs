"""Weekend DAM change vs LAST weekend's: news = g(this Monday) - g(last Monday) (or the mean of the last two), so the usual
weekend dip cancels. g_A = DAM(Mon) - mean(DAM Sat, Sun); g_B = DAM(Mon) - (0.25 Sat + 0.5 Sun + 1.0 Mon)/1.75.
(1) MorningPulse overlay on Mondays: s = mu + alpha * news (production backtest).
(2) Standalone Monday trade on sign(news) when |news| >= k: 10:00 bid/ask -> close (t) or close (t+1), delivery month, exact fees.

  uv run python -m analysis.scripts.weekend_vs_last_weekend
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from analysis.scripts.mp_ew_anchor import OOF, overlay
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy.morning_pulse import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_leg_fees_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel


def main() -> None:
    iex = load_iex_bundle(IEX_DIR); P = dict(zip(iex["dam_daily"]["date"], iex["dam_daily"]["mcp_rs_mwh"]))
    mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    oof = pl.read_parquet(OOF).sort("date"); dates = oof["date"].to_list()
    strat = MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0))
    D1 = dt.timedelta(1)

    def g(d, kind):
        if any(d - k * D1 not in P for k in (0, 1, 2)):
            return None
        sat, sun, mon = P[d - 2 * D1], P[d - D1], P[d]
        return mon - (sat + sun) / 2 if kind == "A" else mon - (0.25 * sat + 0.5 * sun + mon) / 1.75

    def news(d, kind, lags):
        if d.weekday() != 0:
            return None
        now = g(d, kind); prev = [g(d - 7 * k * D1, kind) for k in range(1, lags + 1)]
        return None if now is None or None in prev else now - float(np.mean(prev))

    variants = [(k, l) for k in ("A", "B") for l in (1, 2)]
    mons = [d for d in dates if d.weekday() == 0]
    for kind, lags in variants:
        v = np.array([x for x in (news(d, kind, lags) for d in mons) if x is not None])
        print(f"news {kind}, vs last {lags} weekend(s): Mondays {len(v)}, mean ₹{v.mean():+.0f}, sd ₹{v.std():.0f}, positive {np.mean(v > 0):.0%}")

    def bt(name, c, alpha):
        T = pl.DataFrame(run_backtest(mcx, overlay(oof, c, alpha), strat, ddr_map=ddr)["trades"])
        p = T["pnl_rs"].to_numpy(); eq = np.cumsum(T.sort("exit_date")["pnl_rs"].to_numpy())
        m = T.filter(pl.col("entry_date").dt.weekday() == 1)
        yr = {y: T.filter(pl.col("entry_date").dt.year() == y)["pnl_rs"].sum() for y in (2025, 2026)}
        print(f"  {name:<34} n {T.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} DD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} "
              f"| 2025 ₹{yr[2025]:>7,.0f} 2026 ₹{yr[2026]:>9,.0f} | Mondays {m.height} (L{int((m['side'] > 0).sum())}/S{int((m['side'] < 0).sum())}) ₹{m['pnl_rs'].sum():>8,.0f}")

    print("\n(1) MorningPulse overlay, Mondays only")
    bt("today's rule", np.zeros(len(dates)), 0.0)
    for kind, lags in variants:
        c = np.array([news(d, kind, lags) if news(d, kind, lags) is not None else np.nan for d in dates])
        for a in (0.5, 1.0):
            bt(f"{kind} vs last {lags}, a={a}", c, a)

    print("\n(2) standalone Monday trade on sign(news), delivery month, 10:00 bid/ask")
    pan = mcx.sort("ticker", "date").with_columns(pl.col("cb").shift(-1).over("ticker").alias("cb1"), pl.col("ca").shift(-1).over("ticker").alias("ca1"))
    pan = pan.filter(pl.col("in_deliv") & (pl.col("date").dt.weekday() == 1))
    for kind, lags in variants:
        for k in (0, 50, 100):
            for ex in ("close t", "close t+1"):
                pn = []
                for r in pan.iter_rows(named=True):
                    nv = news(r["date"], kind, lags)
                    if nv is None or abs(nv) < k or r["b10"] is None or not np.isfinite(r["b10"]):
                        continue
                    s = 1 if nv > 0 else -1; e = r["a10"] if s > 0 else r["b10"]
                    xb, xa = (r["cb"], r["ca"]) if ex == "close t" else (r["cb1"], r["ca1"])
                    if xb is None or not np.isfinite(xb):
                        continue
                    x = xb if s > 0 else xa
                    pn.append(s * (x - e) * 50 - sum(exact_leg_fees_rs(e, x, s)))
                pn = np.array(pn)
                if len(pn) >= 5:
                    print(f"  {kind} vs last {lags} |news|>={k:<3} -> {ex:<9} n {len(pn):>3} ₹{pn.sum():>8,.0f}  per trade ₹{pn.mean():>+7,.0f}  hit {np.mean(pn > 0):.0%}  t {pn.mean() / (pn.std(ddof=1) / math.sqrt(len(pn))):+.2f}")


if __name__ == "__main__":
    main()
