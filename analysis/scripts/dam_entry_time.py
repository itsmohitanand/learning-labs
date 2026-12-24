"""DAM15 entry-time sensitivity: |dDAM| >= k, enter at E (15:30..20:00), exit next trading day at X (same contract), 1 lot, fees.

  uv run python -m analysis.scripts.dam_entry_time
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.scripts.tick_shock import load_front_ticks
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel

TIMES = ["09:30", "15:00", "15:30", "16:00", "16:30", "17:00", "18:00", "20:00"]


def main() -> None:
    q = load_front_ticks().filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice"))).sort("day", "seq")
    Q = q.group_by("day").agg(pl.col("ts").last().alias("tcl"))
    for hm in TIMES:
        t = int(hm[:2]) * 3600 + int(hm[3:]) * 60
        Q = Q.join(q.filter(pl.col("ts") <= t).group_by("day").agg(pl.col("BuyPrice").last().alias(f"b{hm}"), pl.col("SellPrice").last().alias(f"a{hm}"),
                                                                   pl.col("ts").last().alias(f"t{hm}")), on="day", how="left")
    exps = np.array(sorted(load_mcx_rank1_panel(TICK_DIR, entry_window=(920, 930))["expiry"].cast(pl.Date).unique().to_list()), dtype="datetime64[D]")
    Q = Q.sort("day").filter(pl.col("tcl") >= 21 * 3600)
    d = Q["day"].cast(pl.Date).to_numpy().astype("datetime64[D]")
    tk = exps[np.minimum(np.searchsorted(exps, d, side="right"), len(exps) - 1)]
    dam = load_iex_bundle(IEX_DIR)["dam_daily"].sort("date").select(pl.col("date").alias("day"), (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("ddam"))
    dd = Q.join(dam, on="day", how="left")["ddam"].to_numpy()
    day = Q["day"].to_list(); half = day[len(day) // 2]
    C = {c: Q[c].to_numpy() for c in Q.columns if c != "day"}
    for k in (300, 500):
        print(f"--- |dDAM| >= ₹{k} ---")
        for E in TIMES[1:]:
            for X in ("09:30", "15:30", E):
                res, busy = [], -1
                tE = int(E[:2]) * 3600 + int(E[3:]) * 60
                for i in range(len(day) - 1):
                    if i <= busy or not np.isfinite(dd[i]) or abs(dd[i]) < k or not np.isfinite(C[f"b{E}"][i]) or C[f"t{E}"][i] < tE - 1800:
                        continue
                    j = i + 1
                    if tk[j] != tk[i] or not np.isfinite(C[f"b{X}"][j]):
                        continue
                    s = int(np.sign(dd[i]))
                    ent, ex = (C[f"a{E}"][i], C[f"b{X}"][j]) if s > 0 else (C[f"b{E}"][i], C[f"a{X}"][j])
                    res.append((day[i], s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
                    busy = i if X < E else j
                T = pl.DataFrame(res, schema=["d", "pnl"], orient="row")
                mo = T.group_by(pl.col("d").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
                eq = T["pnl"].cum_sum()
                print(f"  enter {E} exit next {X}: trades {T.height:3d}  net ₹{T['pnl'].sum():>9,.0f}  per ₹{T['pnl'].mean():>6,.0f}  "
                      f"win {(T['pnl'] > 0).mean() * 100:4.1f}%  maxDD ₹{float((eq - eq.cum_max()).min()):>8,.0f}  +mo {np.sum(mo > 0):2d}/{len(mo)}  "
                      f"t {mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo))):+.2f}  | ₹{T.filter(pl.col('d') < half)['pnl'].sum():,.0f} / ₹{T.filter(pl.col('d') >= half)['pnl'].sum():,.0f}")
        print()


if __name__ == "__main__":
    main()
