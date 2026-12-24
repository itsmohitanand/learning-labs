"""One XGB model for three entry times (10:00, 12:00, 18:00) with a one-hot entry-time input, predicting the futures move
from entry to a fixed exit (close t+1, or close t+2).

Each entry sees only what is known by then:
  all      53 MorningPulse features, OOF MorningPulse forecast (mu, sd, p_win), overnight/prev-day move, days left in the month,
           month-settled share, fair-value gaps (10:00 snapshot), move since 10:00 (0 at 10:00), spread at entry.
  18:00    + DAM(t+1) (published 15:00): DAM(t+1)-DAM(t), DAM(t+1)-(DAM(t)+mu) (surprise vs MorningPulse), DAM(t+1)-mid.
           Missing (NaN) at 10:00/12:00 — XGB learns a default branch.
Variants: pooled, pooled without calendar (days_left, w_k), pooled + coal, separate model per entry time.
Monthly expanding walk-forward from 2025-11; training rows whose exit date reaches the test month are dropped.
Trading: 1 lot, bid/ask both sides, ₹90 fees; "top half" = |pred| above the median of earlier OOF preds for that entry
time. t-stats cluster by month. Entries at 3 times a day overlap; per-time rows are the honest unit.

  uv run python -m analysis.scripts.mcx_direct_pooled
"""

from __future__ import annotations

import numpy as np
import polars as pl
import xgboost as xgb
from scipy import stats

from analysis.scripts import mcx_direct_model as M
from analysis.scripts.fair_value_snapshots import cluster_t
from prod.quant.features import FEATURE_COLS_53
from prod.tech.coal_stock import COAL_FEATURE_COLS, coal_features

ENTRIES = {"e10": "s10", "e12": "s12", "e18": "s18"}
HORIZONS = {"close_t1": 1, "close_t2": 2}
ONEHOT = ["is_e10", "is_e12", "is_e18"]
COMMON = ["d_on", "d_prevday", "days_left", "w_k", "sig_anchor", "gap_imp_anchor", "dam_minus_mid", "mtd_minus_mid", "d_since10", "spread_entry"]
LATE = ["dam_next_chg", "dam_next_vs_mp", "dam_next_minus_mid"]
CAL = ["days_left", "w_k"]


def build() -> pl.DataFrame:
    base = M.build()  # one row per day, entry fields at s10/s12/s18, exits at close t+1/t+2
    w = pl.read_parquet(M.DATA_DIR / "datasets" / "intraday_windows.parquet").select("date", "dam_next")
    base = base.join(w, on="date", how="left")
    coal = coal_features(base["date"]).select("date", *COAL_FEATURE_COLS)
    base = base.join(coal, on="date", how="left")
    parts = []
    for e, s in ENTRIES.items():
        late = e == "e18"
        p = base.filter(pl.col(f"{s}_mid").is_not_null()).with_columns(
            pl.lit(e).alias("entry"),
            *[pl.lit(1.0 if o == f"is_{e}" else 0.0).alias(o) for o in ONEHOT],
            pl.col(f"{s}_bid").alias("in_bid"), pl.col(f"{s}_ask").alias("in_ask"), pl.col(f"{s}_mid").alias("in_mid"),
            (pl.col(f"{s}_mid") - pl.col("s10_mid")).alias("d_since10"),
            (pl.col(f"{s}_ask") - pl.col(f"{s}_bid")).alias("spread_entry"),
            (pl.col("mcp_rs_mwh") - pl.col(f"{s}_mid")).alias("dam_minus_mid"),
            *[(pl.col("dam_next") - pl.col("mcp_rs_mwh") if late else pl.lit(None, pl.Float64)).alias("dam_next_chg"),
              (pl.col("dam_next") - pl.col("mcp_rs_mwh") - pl.col("mu") if late else pl.lit(None, pl.Float64)).alias("dam_next_vs_mp"),
              (pl.col("dam_next") - pl.col(f"{s}_mid") if late else pl.lit(None, pl.Float64)).alias("dam_next_minus_mid")],
        )
        for h in HORIZONS:
            p = p.with_columns((pl.col(f"{h}_mid") - pl.col("in_mid")).alias(f"y_{h}"))
        parts.append(p)
    return pl.concat(parts, how="diagonal_relaxed").sort("date", "entry")


VARIANTS = {
    "pooled": FEATURE_COLS_53 + M.MP + COMMON + LATE + ONEHOT,
    "pooled no-calendar": [c for c in FEATURE_COLS_53 + M.MP + COMMON + LATE + ONEHOT if c not in CAL],
    "pooled + coal": FEATURE_COLS_53 + M.MP + COMMON + LATE + ONEHOT + COAL_FEATURE_COLS,
    "separate per time": FEATURE_COLS_53 + M.MP + COMMON + LATE,
}


def walk_forward(df: pl.DataFrame, h: str, cols: list[str], separate: bool) -> pl.DataFrame:
    y = f"y_{h}"
    d = df.filter(pl.col(y).is_not_null())
    out = []
    for m in sorted(x for x in d["m"].unique().to_list() if x >= M.FIRST_TEST):
        tr_all = d.filter((pl.col("m") < m) & (pl.col("date") < pl.lit(m).str.to_date() - pl.duration(days=HORIZONS[h] + 1)))
        te_all = d.filter(pl.col("m") == m)
        groups = [(e, tr_all.filter(pl.col("entry") == e), te_all.filter(pl.col("entry") == e)) for e in ENTRIES] if separate else [(None, tr_all, te_all)]
        for _, tr, te in groups:
            if te.is_empty():
                continue
            bst = xgb.train(M.XGB_PARAMS, xgb.DMatrix(tr.select(cols).to_numpy().astype(float), label=tr[y].to_numpy()), num_boost_round=300)
            out.append(te.select("date", "m", "entry", "mu", "p_win", y, "in_bid", "in_ask", f"{h}_bid", f"{h}_ask")
                       .with_columns(pl.Series("pred", bst.predict(xgb.DMatrix(te.select(cols).to_numpy().astype(float))))))
    return pl.concat(out).sort("date", "entry")


def score(o: pl.DataFrame, h: str) -> list[dict]:
    rows = []
    for e in [*ENTRIES, "all 3"]:
        g = o if e == "all 3" else o.filter(pl.col("entry") == e)
        p, yv, mo = g["pred"].to_numpy(), g[f"y_{h}"].to_numpy(), g["m"].to_numpy()
        keep = np.zeros(len(p), bool)
        for ent in ENTRIES:  # top-half threshold per entry time, from earlier OOF only
            idx = g["entry"].to_numpy() == ent
            keep[idx] = M.expanding_top_half(p[idx], mo[idx])
        side = np.sign(p) * keep
        eb, ea, xb, xa = (g[c].to_numpy() for c in ("in_bid", "in_ask", f"{h}_bid", f"{h}_ask"))
        pnl = np.where(side > 0, xb - ea, np.where(side < 0, eb - xa, 0.0)) * M.LOT - M.FEE * (side != 0)
        tr = side != 0
        t, pv, _ = cluster_t(pnl[tr], mo[tr])
        pm = pl.DataFrame({"m": mo[tr], "p": pnl[tr]}).group_by("m").agg(pl.col("p").sum())
        rows.append({"entry": e, "rho": round(float(stats.spearmanr(p, yv).statistic), 3), "n": int(tr.sum()),
                     "hit": round(float(np.mean(np.sign(side[tr]) == np.sign(yv[tr]))), 3), "total_rs": round(float(pnl.sum())),
                     "avg_rs": round(float(pnl[tr].mean())), "t": round(t, 2), "p": round(pv, 3), "pos_m": f"{int((pm['p'] > 0).sum())}/{pm.height}"})
    return rows


def main() -> int:
    df = build()
    print(f"rows {df.height} ({df['date'].n_unique()} days x up to 3 entries), test from {M.FIRST_TEST}")
    res = []
    for h in HORIZONS:
        for v, cols in VARIANTS.items():
            o = walk_forward(df, h, cols, separate=v.startswith("separate"))
            res += [{"exit": h, "variant": v, **r} for r in score(o, h)]
            if v == "pooled" and h == "close_t1":
                o.write_parquet(M.DATA_DIR / "datasets" / "mcx_direct_pooled_oof.parquet")
    with pl.Config(tbl_rows=80, tbl_width_chars=220, tbl_cols=20):
        print(pl.DataFrame(res))
    # importance of the pooled close_t1 model on all data
    cols = VARIANTS["pooled"]
    d = df.filter(pl.col("y_close_t1").is_not_null())
    b = xgb.train(M.XGB_PARAMS, xgb.DMatrix(d.select(cols).to_numpy().astype(float), label=d["y_close_t1"].to_numpy(), feature_names=cols), 300)
    g = sorted(b.get_score(importance_type="total_gain").items(), key=lambda x: -x[1])
    tot = sum(v for _, v in g)
    print("pooled close_t1 top inputs:", [(k, f"{v / tot:.0%}") for k, v in g[:12]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
