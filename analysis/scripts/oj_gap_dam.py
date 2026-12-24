"""OJ on long gaps (weekend/holiday): add a forecast of the DAM prints the market sees before the 09:30 exit but the
model does not know at 23:20 on p (days p+2 .. exit day d). Causal seasonal forecast for each missing day u:
    DAM_hat(u) = DAM(u-7) + [DAM(p+1) - DAM(p+1-7)]     (same weekday last week + the latest week-on-week shift)
Features: oj_gap_days, oj_gap_dam_hat - DAM(p+1), oj_gap_dam_hat - tonight's mid. Weeknights: no missing days (hat = DAM(p+1)).

  uv run python -m analysis.scripts.oj_gap_dam
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from prod.quant.models.overnight_jump import OvernightJumpModel, build_oj_training_panel
from prod.tech.config import IEX_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle

D = dt.timedelta


def add_gap_features(P: pl.DataFrame) -> pl.DataFrame:
    dam = dict(zip(*load_iex_bundle(IEX_DIR)["dam_daily"].select("date", "mcp_rs_mwh").to_dict(as_series=False).values()))
    n, hat = [], []
    for p, d in zip(P["p"].to_list(), P["date"].to_list()):
        p1 = p + D(days=1)
        shift = dam[p1] - dam.get(p1 - D(days=7), dam[p1])
        miss = [p + D(days=k) for k in range(2, (d - p).days + 1)]
        preds = [dam.get(u - D(days=7), dam[p1]) + shift for u in miss]
        n.append(len(miss)); hat.append(np.mean(preds) if preds else dam[p1])
    return P.with_columns(pl.Series("oj_gap_days", n, dtype=pl.Float64), pl.Series("gap_hat", hat)).with_columns(
        (pl.col("gap_hat") - pl.col("dam_p1")).alias("oj_gap_ddam_hat"),
        (pl.col("gap_hat") - pl.col("p_close")).alias("oj_gap_basis_hat"))


def wf(P: pl.DataFrame, cols: list[str], thr: float = 15.0) -> pl.DataFrame:
    out, m = [], dt.date(2025, 11, 1)
    while m <= dt.date(2026, 12, 1):
        nx = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        tr, te = P.filter(pl.col("date") < m), P.filter((pl.col("date") >= m) & (pl.col("date") < nx))
        if te.height:
            mod = OvernightJumpModel().fit(tr.select(cols).to_numpy().astype(float), tr["y"].to_numpy(), cols)
            out.append(te.with_columns(pl.Series("pred", mod.predict(te.select(cols).to_numpy().astype(float)))))
        m = nx
    W = pl.concat(out)
    s = np.where(W["pred"].abs() >= thr, np.sign(W["pred"]), 0)
    ent, ex = np.where(s > 0, W["p_ca"], W["p_cb"]), np.where(s > 0, W["b10"], W["a10"])
    fee = np.array([exact_rt_fee_rs(min(a, b), max(a, b)) for a, b in zip(ent, ex)])
    return W.with_columns(pl.Series("side", s), pl.Series("pnl", np.where(s != 0, s * (ex - ent) * 50 - fee, 0.0)))


def report(name: str, W: pl.DataFrame) -> None:
    for label, f in (("all nights", pl.lit(True)), ("long gaps (>1 day)", pl.col("oj_gap_days") > 0), ("weeknights", pl.col("oj_gap_days") == 0)):
        X = W.filter(f); T = X.filter(pl.col("side") != 0)
        eq = T["pnl"].cum_sum()
        dd = float((eq - eq.cum_max()).min()) if T.height else 0.0
        print(f"{name:34s} {label:19s} nights {X.height:3d} corr {np.corrcoef(X['pred'], X['y'])[0, 1]:+.3f}  trades {T.height:3d}  "
              f"net ₹{T['pnl'].sum():>9,.0f}  win {(T['pnl'] > 0).mean() * 100 if T.height else 0:4.0f}%  maxDD ₹{dd:>8,.0f}")


def main() -> None:
    P, cols = build_oj_training_panel()
    P = add_gap_features(P)
    gap = P.filter(pl.col("oj_gap_days") > 0)
    print(f"{gap.height} long-gap nights; corr(predicted gap ΔDAM, move) {np.corrcoef(gap['oj_gap_ddam_hat'], gap['y'])[0, 1]:+.3f}, "
          f"corr(DAM(p+1) basis, move) {np.corrcoef(gap['oj_dam_basis'], gap['y'])[0, 1]:+.3f}\n")
    report("current", wf(P, cols))
    report("+ predicted gap DAM (3 features)", wf(P, cols + ["oj_gap_days", "oj_gap_ddam_hat", "oj_gap_basis_hat"]))
    report("+ predicted gap ΔDAM only", wf(P, cols + ["oj_gap_ddam_hat"]))


if __name__ == "__main__":
    main()
