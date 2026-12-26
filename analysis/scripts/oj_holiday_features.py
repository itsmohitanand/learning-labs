"""OvernightJump with holiday / settlement-timing inputs: walk-forward vs the current OJ inputs (research only).

New inputs, all known at 23:20 on p (exit at 09:30 on the next trading day d):
  oj_unseen_w      share of the delivery-month settlement printed while the market is closed: DAM days p+2..d (published
                   before the 09:30 exit, unknown at entry) that fall in the contract's month, / days in month
  oj_unseen_drift  their expected effect on the settlement: sum over those days of (same weekday of the latest known week
                   - tonight's mid) / days in month      (Fri night: Sunday + Monday prints; before a holiday: more)
  oj_rest_w        share of the settlement still unknown at entry (days after p+1 in the contract month / days in month;
                   1 before the delivery month)
  oj_hol_nights    closed nights that are not weekend nights (holidays)
Models are fitted in memory month by month exactly like prod (train on nights with exit before the 1st of the month);
nothing is written to prod_models/.

  uv run python -m analysis.scripts.oj_holiday_features
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from prod.quant.models.overnight_jump import OvernightJumpModel, build_oj_training_panel
from prod.tech.config import IEX_DIR
from prod.tech.costs import exact_rt_fee_rs

NEW = ["oj_unseen_w", "oj_unseen_drift", "oj_rest_w", "oj_hol_nights"]


def add_holiday_features(panel: pl.DataFrame) -> pl.DataFrame:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", "mcp_rs_mwh")
    P = dict(zip(dam["date"], dam["mcp_rs_mwh"]))
    uw, ud, rw, hn = [], [], [], []
    for p, d, exp, close in panel.select("p", "date", "expiry", "p_close").iter_rows():
        known_to = p + dt.timedelta(1)
        y, m = exp.year, exp.month
        dim = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
        unseen = [known_to + dt.timedelta(i) for i in range(1, (d - known_to).days + 1)]  # p+2 .. d
        in_m = [x for x in unseen if (x.year, x.month) == (y, m)]
        def phat(x):
            k = 1
            while x - dt.timedelta(7 * k) > known_to:
                k += 1
            return P.get(x - dt.timedelta(7 * k), np.nan)
        uw.append(len(in_m) / dim)
        ud.append(sum(phat(x) - close for x in in_m) / dim if in_m else 0.0)
        if (known_to.year, known_to.month) == (y, m):
            rw.append(sum(1 for i in range(1, 40) if (known_to + dt.timedelta(i)).month == m and (known_to + dt.timedelta(i)).year == y) / dim)
        else:
            rw.append(1.0)
        closed = [p + dt.timedelta(i) for i in range(1, (d - p).days)]  # calendar days strictly between p and d
        hn.append(sum(1 for x in closed if x.weekday() < 5))
    return panel.with_columns(pl.Series("oj_unseen_w", uw), pl.Series("oj_unseen_drift", ud),
                              pl.Series("oj_rest_w", rw), pl.Series("oj_hol_nights", hn, dtype=pl.Float64))


def walk_forward(panel: pl.DataFrame, cols: list[str], months: list[dt.date], thr: float = 15.0) -> pl.DataFrame:
    out = []
    for m in months:
        nxt = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        tr = panel.filter(pl.col("date") < m); te = panel.filter((pl.col("date") >= m) & (pl.col("date") < nxt))
        if tr.height < 60 or te.is_empty():
            continue
        mdl = OvernightJumpModel().fit(tr.select(cols).to_numpy().astype(float), tr["y"].to_numpy(), cols)
        pred = mdl.predict(te.select(cols).to_numpy().astype(float))
        side = np.where(np.abs(pred) >= thr, np.sign(pred), 0).astype(int)
        ent = np.where(side > 0, te["p_ca"], te["p_cb"]); ex = np.where(side > 0, te["b10"], te["a10"])
        fee = np.array([exact_rt_fee_rs(min(a, b), max(a, b)) for a, b in zip(ent, ex)])
        out.append(te.select("p", "date", "y", "oj_nights", "oj_hol_nights", "oj_unseen_w").with_columns(
            pl.Series("pred", pred), pl.Series("side", side),
            pl.Series("pnl", np.where(side != 0, side * (ex - ent) * 50 - fee, 0.0))))
    return pl.concat(out)


def summary(name: str, r: pl.DataFrame) -> None:
    t = r.filter(pl.col("side") != 0)
    mon = r.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    d = r.group_by("date").agg(pl.col("pnl").sum())["pnl"].to_numpy()
    eq = np.cumsum(r.sort("date")["pnl"].to_numpy()); dd = (eq - np.maximum.accumulate(eq)).min()
    multi = t.filter(pl.col("oj_nights") >= 2)
    hol = t.filter(pl.col("oj_hol_nights") >= 1)
    print(f"{name:<26} trades {t.height:>3}  total ₹{r['pnl'].sum():>9,.0f}  hit {float((t['pnl'] > 0).mean()):.0%}  "
          f"pos months {np.sum(mon > 0)}/{len(mon)}  maxDD ₹{dd:,.0f}  t {d.mean() / (d.std(ddof=1) / math.sqrt(len(d))):+.2f} | "
          f"2+ nights: {multi.height} ₹{multi['pnl'].sum():,.0f} | holiday: {hol.height} ₹{hol['pnl'].sum():,.0f}")


def main() -> None:
    panel, cols = build_oj_training_panel()
    panel = add_holiday_features(panel.drop_nulls(cols))
    print(f"nights {panel.height} ({panel['date'].min()} -> {panel['date'].max()}); nights>=2: {(panel['oj_nights'] >= 2).sum()}, "
          f"holiday nights: {(panel['oj_hol_nights'] >= 1).sum()}, unseen settlement share>0: {(panel['oj_unseen_w'] > 0).sum()}")
    print("by nights to exit: mean |overnight move| ₹/MWh", panel.group_by("oj_nights").agg(pl.len(), pl.col("y").abs().mean().round(1)).sort("oj_nights").rows())
    s = panel.filter(pl.col("oj_unseen_w") > 0)
    print(f"corr(unseen drift, overnight move) on {s.height} nights: {np.corrcoef(s['oj_unseen_drift'], s['y'])[0, 1]:+.3f}")
    months = [dt.date(2025, 11, 1)] + [dt.date(2026, m, 1) for m in range(1, 13)]
    base = walk_forward(panel, cols, months)
    new = walk_forward(panel, cols + NEW, months)
    summary("current OJ inputs", base)
    summary("+ holiday/settlement", new)
    for k in (0, 1):
        print(f"  ... with {'' if k else 'no '}unseen prints:",
              f"current ₹{base.filter((pl.col('oj_unseen_w') > 0) == bool(k))['pnl'].sum():,.0f}",
              f"| new ₹{new.filter((pl.col('oj_unseen_w') > 0) == bool(k))['pnl'].sum():,.0f}")


if __name__ == "__main__":
    main()
