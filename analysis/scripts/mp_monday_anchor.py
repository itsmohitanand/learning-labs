"""MorningPulse: weekend anchor on MONDAYS only (Sat, Sun, Mon DAMs), vs today's rule and the Mon/Tue shadow.

  uv run python -m analysis.scripts.mp_monday_anchor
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
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel


def main() -> None:
    oof = pl.read_parquet(OOF).sort("date")
    iex = load_iex_bundle(IEX_DIR); mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    dam = iex["dam_daily"].select("date", "mcp_rs_mwh").sort("date"); P = dict(zip(dam["date"], dam["mcp_rs_mwh"]))
    strat = MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0))
    dates = oof["date"].to_list(); wd = np.array([d.weekday() for d in dates])
    closes = {(r["ticker"], r["date"]): (r["cb"] + r["ca"]) / 2 for r in mcx.select("ticker", "date", "cb", "ca").iter_rows(named=True)
              if r["cb"] is not None and r["ca"] is not None and np.isfinite(r["cb"]) and np.isfinite(r["ca"])}
    tdays = sorted(mcx["date"].unique().to_list())

    def ew_c(h):
        e = dict(zip(dam["date"], dam.select(pl.col("mcp_rs_mwh").ewm_mean(alpha=1 - 0.5 ** (1 / h), adjust=True))["mcp_rs_mwh"]))
        return np.array([P[d] - e[d] if d in P else np.nan for d in dates])

    def satsunmon_c(h):  # weights over Sat, Sun, Mon only, newest heaviest, sum to 1
        out = np.full(len(dates), np.nan)
        for i, d in enumerate(dates):
            win = [d - dt.timedelta(k) for k in (2, 1, 0)]
            if d.weekday() == 0 and all(x in P for x in win):
                w = np.array([0.5 ** ((d - x).days / h) for x in win]); w /= w.sum()
                out[i] = P[d] - float(np.dot(w, [P[x] for x in win]))
        return out

    def run(c, alpha, mask):
        cc = np.where(mask, c, np.nan)
        return pl.DataFrame(run_backtest(mcx, overlay(oof, cc, alpha), strat, ddr_map=ddr)["trades"])

    def monthly(T):
        rows = []
        for t in T.iter_rows(named=True):
            days = [d for d in tdays if t["entry_date"] <= d <= t["exit_date"]]; prev = t["entry_px"]
            for k, d in enumerate(days):
                px = t["exit_px"] if k == len(days) - 1 else closes.get((t["ticker"], d), prev)
                rows.append({"m": d.strftime("%Y-%m"), "pnl": t["side"] * (px - prev) * 50 - (t["fee_rs"] if k == 0 else 0.0)}); prev = px
        return dict(pl.DataFrame(rows).group_by("m").agg(pl.col("pnl").sum()).iter_rows())

    def stats(name, T):
        p = T["pnl_rs"].to_numpy(); eq = np.cumsum(T.sort("exit_date")["pnl_rs"].to_numpy())
        yr = {y: T.filter(pl.col("entry_date").dt.year() == y)["pnl_rs"].sum() for y in (2025, 2026)}
        print(f"{name:<44} n {T.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} "
              f"DD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} | 2025 ₹{yr[2025]:>7,.0f} 2026 ₹{yr[2026]:>9,.0f}")

    mon, montue = wd == 0, np.isin(wd, [0, 1])
    R = run(np.zeros(len(dates)), 0.0, mon)
    runs = {"today's rule": R}
    for h in (1.0, 2.0):
        for a in (0.5, 1.0):
            runs[f"Mon only, Sat/Sun/Mon weights h={h:g}, a={a}"] = run(satsunmon_c(h), a, mon)
    for a in (0.5, 1.0):
        runs[f"Mon only, long EW h=2, a={a}"] = run(ew_c(2.0), a, mon)
    runs["shadow: Mon+Tue long EW h=2, a=0.5"] = run(ew_c(2.0), 0.5, montue)
    for k, T in runs.items():
        stats(k, T)

    pick = "Mon only, Sat/Sun/Mon weights h=1, a=0.5"
    mR, mA, mS = monthly(R), monthly(runs[pick]), monthly(runs["shadow: Mon+Tue long EW h=2, a=0.5"])
    print(f"\nmonthly P&L earned (daily marks): today's rule vs [{pick}] vs the shadow")
    cr = ca = cs = 0.0
    for m in sorted(set(mR) | set(mA) | set(mS)):
        r, a, s = mR.get(m, 0.0), mA.get(m, 0.0), mS.get(m, 0.0); cr += r; ca += a; cs += s
        print(f"{m}  today ₹{r:>9,.0f}  Mon-only ₹{a:>9,.0f}  diff {a - r:>+8,.0f}  | shadow ₹{s:>9,.0f}  diff {s - r:>+8,.0f} | cum diff Mon-only {ca - cr:>+8,.0f}  shadow {cs - cr:>+8,.0f}")


if __name__ == "__main__":
    main()
