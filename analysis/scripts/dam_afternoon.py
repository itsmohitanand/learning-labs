"""Afternoon DAM follow-through: after DAM(t+1) is public (by 15:00 IST), does the futures keep moving its way?

Signals at entry time E (15:00 / 15:30 / 16:00), front-month contract, cross the spread in and out, exact fees, 1 lot:
  price : direction of the futures mid move 13:00 -> 15:00 (while the DAM result comes out)
  dDAM  : sign of DAM(t+1) - DAM(t), |dDAM| >= k
  surp  : sign of the DAM surprise = actual dDAM - MorningPulse's morning forecast mu (walk-forward OOF), |surp| >= k
Exit: today's close, or the next trading day's close (same contract).

  uv run python -m analysis.scripts.dam_afternoon
"""

from __future__ import annotations

import numpy as np
import polars as pl

from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel


def snap(hm: tuple[int, int], name: str) -> pl.DataFrame:
    t = hm[0] * 60 + hm[1]
    P = load_mcx_rank1_panel(TICK_DIR, entry_window=(t - 10, t))
    return P.select("date", "ticker", pl.col("b10").alias(f"b_{name}"), pl.col("a10").alias(f"a_{name}"),
                    *([pl.col("cb"), pl.col("ca"), pl.col("p1_cb"), pl.col("p1_ca"), pl.col("in_deliv")] if name == "e15" else []))


def main() -> None:
    P = snap((15, 0), "e15").join(snap((13, 0), "s13"), on=["date", "ticker"]).join(snap((15, 30), "e1530"), on=["date", "ticker"]) \
        .join(snap((16, 0), "e16"), on=["date", "ticker"])
    dam = load_iex_bundle(IEX_DIR)["dam_daily"].sort("date").select("date", "mcp_rs_mwh")
    dam = dam.with_columns((pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("ddam"))
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu")
    D = P.join(dam.select("date", "ddam"), on="date").join(oof, on="date", how="left").with_columns(
        (pl.col("ddam") - pl.col("mu")).alias("surp"),
        ((pl.col("b_e15") + pl.col("a_e15")) / 2 - (pl.col("b_s13") + pl.col("a_s13")) / 2).alias("pmove")).sort("date")
    D = D.filter(pl.col("b_e15").is_finite() & pl.col("b_s13").is_finite() & pl.col("cb").is_finite())
    half = D["date"].to_list()[D.height // 2]
    mid15 = (D["b_e15"] + D["a_e15"]) / 2
    print(f"{D.height} days {D['date'].min()} -> {D['date'].max()}")
    print(f"corr with 15:00->close move:  price 13->15 {np.corrcoef(D['pmove'], (D['cb'] + D['ca']) / 2 - mid15)[0, 1]:+.3f}, "
          f"dDAM {np.corrcoef(D['ddam'], (D['cb'] + D['ca']) / 2 - mid15)[0, 1]:+.3f}")
    nd = D.filter(pl.col("p1_cb").is_finite())
    m15 = (nd["b_e15"] + nd["a_e15"]) / 2; y1 = (nd["p1_cb"] + nd["p1_ca"]) / 2 - m15
    ok = nd["surp"].is_finite()
    print(f"corr with 15:00->next close:  price 13->15 {np.corrcoef(nd['pmove'], y1)[0, 1]:+.3f}, dDAM {np.corrcoef(nd['ddam'], y1)[0, 1]:+.3f}, "
          f"surprise {np.corrcoef(nd.filter(ok)['surp'], y1.filter(ok))[0, 1]:+.3f}\n")

    def run(label, sig, entry, exit_next):
        b, a = D[f"b_{entry}"].to_numpy(), D[f"a_{entry}"].to_numpy()
        xb, xa = (D["p1_cb"], D["p1_ca"]) if exit_next else (D["cb"], D["ca"])
        xb, xa = xb.to_numpy(), xa.to_numpy()
        s = np.nan_to_num(sig).astype(int)
        s = np.where(np.isfinite(b) & np.isfinite(xb), s, 0)
        ent = np.where(s > 0, a, b); ex = np.where(s > 0, xb, xa)
        fee = np.array([exact_rt_fee_rs(min(x, y), max(x, y)) if v else 0 for x, y, v in zip(ent, ex, s)])
        pnl = np.where(s != 0, s * (ex - ent) * 50 - fee, 0.0)
        T = D.select("date").with_columns(pl.Series("pnl", pnl)).filter(pl.Series(s != 0))
        if T.height < 15:
            return
        mo = T.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
        eq = T["pnl"].cum_sum()
        h1, h2 = T.filter(pl.col("date") < half)["pnl"].sum(), T.filter(pl.col("date") >= half)["pnl"].sum()
        tt = mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo)))
        print(f"{label:30s} in {entry[1:]:>4s} out {'next close' if exit_next else 'close':10s} trades {T.height:3d}  net ₹{T['pnl'].sum():>9,.0f}  "
              f"per ₹{T['pnl'].mean():>6,.0f}  win {(T['pnl'] > 0).mean() * 100:4.1f}%  maxDD ₹{float((eq - eq.cum_max()).min()):>8,.0f}  "
              f"+mo {np.sum(mo > 0)}/{len(mo)}  t {tt:+.2f}  | ₹{h1:,.0f} / ₹{h2:,.0f}")

    pm, dd, sp = D["pmove"].to_numpy(), D["ddam"].to_numpy(), D["surp"].to_numpy()
    for exit_next in (False, True):
        for entry in ("e15", "e1530", "e16"):
            for k in (0.5, 20):
                run(f"price 13->15 |move|>={k}", np.where(np.abs(pm) >= k, np.sign(pm), 0), entry, exit_next)
            for k in (150, 300, 500):
                run(f"dDAM |dDAM|>={k}", np.where(np.abs(dd) >= k, np.sign(dd), 0), entry, exit_next)
            for k in (150, 300):
                run(f"surprise |surp|>={k}", np.where(np.abs(np.nan_to_num(sp)) >= k, np.sign(np.nan_to_num(sp)), 0), entry, exit_next)
        print()


if __name__ == "__main__":
    main()
