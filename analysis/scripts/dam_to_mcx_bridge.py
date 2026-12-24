"""Bridge: MorningPulse ΔDAM forecast -> expected futures move (10:00 t -> close t+1), with a few economic inputs.

The front futures settle on the month's volume-weighted DAM, so at 10:00 on day t (DAM known through t):
  FV_hat = w_k * MTD + (1 - w_k) * (DAM_t + mu)      fair value if the rest of the month prints at tomorrow's forecast
  fv_gap = FV_hat - F                                 positive -> futures look cheap
  w_k = share of the month's volume already settled (est.), MTD = month-to-date VWAP, F = futures mid at 10:00.

Small linear models (no intercept, so 16 months cannot teach a trend), monthly expanding walk-forward from 2025-11:
  mu | fv_gap | mu+fv_gap+dam_gap | the same in % of F | + uncertainty scaling (divide by sd or p90-p10)
Trading: 1 lot, sign(pred) when |pred| >= threshold (₹/MWh), entry 10:00 bid/ask, exit close t+1 bid/ask, ₹90 fees.
Baseline on the same rows: MorningPulse rule |mu| * p_win >= 190. t-stats cluster by month; consecutive days overlap.

  uv run python -m analysis.scripts.dam_to_mcx_bridge
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import stats

from analysis.scripts.fair_value_snapshots import cluster_t
from prod.tech.config import DATA_DIR, MCX_CACHE_DIR

LOT, FEE, FIRST_TEST = 50.0, 90.0, "2025-11"


def build() -> pl.DataFrame:
    w = pl.read_parquet(DATA_DIR / "datasets" / "intraday_windows.parquet").sort("ticker", "date").with_columns(
        *[pl.col(f"s23_{k}").shift(-1).over("ticker").alias(f"x_{k}") for k in ("bid", "ask", "mid")])
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter(pl.col("snap_min") == 600).select(
        "date", "ticker", "w_k", (pl.col("pv_k") / pl.col("v_k")).alias("mtd"), "implied_vwap_r")
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win", "p10", "p50", "p90")
    d = (w.select("date", "ticker", "m", "dam", "s10_bid", "s10_ask", "s10_mid", "x_bid", "x_ask", "x_mid")
         .join(fv, on=["date", "ticker"], how="left").join(oof, on="date", how="inner")
         .filter(pl.col("s10_mid").is_not_null() & pl.col("x_mid").is_not_null())
         .with_columns(pl.col("w_k").fill_null(0.0), pl.col("mtd").fill_null(0.0), pl.col("m").str.slice(0, 7))
         .with_columns(
             (pl.col("x_mid") - pl.col("s10_mid")).alias("y"),
             (pl.col("w_k") * pl.col("mtd") + (1 - pl.col("w_k")) * (pl.col("dam") + pl.col("mu")) - pl.col("s10_mid")).alias("fv_gap"),
             (pl.col("dam") - pl.col("s10_mid")).alias("dam_gap"),
             (pl.col("p90") - pl.col("p10")).alias("iqr80"),
         ))
    return d.sort("date")


def specs(d: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (X, scale): prediction = (X @ b) * scale; fit is done on y / scale."""
    F = d["s10_mid"].to_numpy()
    one = np.ones(d.height)
    c = {k: d[k].to_numpy() for k in ("mu", "fv_gap", "dam_gap", "sd", "iqr80", "w_k", "p50", "p_win")}
    return {
        "1 mu": (c["mu"][:, None], one),
        "2 fv_gap": (c["fv_gap"][:, None], one),
        "3 mu+fv_gap+dam_gap": (np.c_[c["mu"], c["fv_gap"], c["dam_gap"]], one),
        "4 same, % of F": (np.c_[c["mu"], c["fv_gap"], c["dam_gap"]] / F[:, None], F),
        "5 fv_gap / sd": ((c["fv_gap"] / c["sd"])[:, None], one),
        "6 fv_gap / (p90-p10)": ((c["fv_gap"] / c["iqr80"])[:, None], one),
        "7 mu+fv_gap+dam_gap, /sd": (np.c_[c["mu"], c["fv_gap"], c["dam_gap"]] / c["sd"][:, None], one),
        "8 mu*(1-w_k)": ((c["mu"] * (1 - c["w_k"]))[:, None], one),
        "9 mu long / mu short": (np.c_[np.clip(c["mu"], 0, None), np.clip(c["mu"], None, 0)], one),
        "10 p50": (c["p50"][:, None], one),
        "11 mu*(2p_win-1)": ((c["mu"] * (2 * c["p_win"] - 1))[:, None], one),
        "12 mu + mu*(1-w_k)": (np.c_[c["mu"], c["mu"] * (1 - c["w_k"])], one),
    }


def walk_forward(d: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    y, months = d["y"].to_numpy(), d["m"].to_numpy()
    preds, coefs = {}, {}
    for name, (X, scale) in specs(d).items():
        p = np.full(d.height, np.nan)
        coefs[name] = []
        for m in sorted(set(months)):
            if m < FIRST_TEST:
                continue
            te = months == m
            tr = (months < m) & (d["date"].to_numpy() < np.datetime64(f"{m}-01") - np.timedelta64(2, "D"))  # exit before test month
            # Huber-ish robustness: winsorise the target at the training 2.5/97.5% before OLS
            yt = y[tr] / scale[tr]
            lo, hi = np.percentile(yt, [2.5, 97.5])
            b, *_ = np.linalg.lstsq(X[tr], np.clip(yt, lo, hi), rcond=None)
            p[te] = (X[te] @ b) * scale[te]
            coefs[name].append((m, b.round(4).tolist()))
        preds[name] = p
    return d.with_columns(*[pl.Series(f"pred::{k}", v) for k, v in preds.items()]).filter(pl.col("m") >= FIRST_TEST), coefs


def pnl_for(o: pl.DataFrame, side: np.ndarray) -> np.ndarray:
    eb, ea, xb, xa = (o[c].to_numpy() for c in ("s10_bid", "s10_ask", "x_bid", "x_ask"))
    return np.where(side > 0, xb - ea, np.where(side < 0, eb - xa, 0.0)) * LOT - FEE * (side != 0)


def row(name: str, o: pl.DataFrame, pred: np.ndarray, side: np.ndarray) -> dict:
    pnl, mo, yv = pnl_for(o, side), o["m"].to_numpy(), o["y"].to_numpy()
    tr = side != 0
    t, p, _ = cluster_t(pnl[tr], mo[tr]) if tr.sum() > 5 else (np.nan, np.nan, 0)
    pm = pl.DataFrame({"m": mo[tr], "p": pnl[tr]}).group_by("m").agg(pl.col("p").sum())
    return {"model": name, "rho": round(float(stats.spearmanr(pred, yv).statistic), 3), "trades": int(tr.sum()),
            "hit": round(float(np.mean(np.sign(side[tr]) == np.sign(yv[tr]))), 3) if tr.any() else None,
            "total_rs": round(float(pnl.sum())), "avg_rs": round(float(pnl[tr].mean())) if tr.any() else 0,
            "t": round(t, 2), "p": round(p, 3), "pos_m": f"{int((pm['p'] > 0).sum())}/{pm.height}"}


def main() -> int:
    d = build()
    o, coefs = walk_forward(d)
    print(f"rows {d.height} ({d['date'].min()} -> {d['date'].max()}), test rows {o.height} from {FIRST_TEST}")
    mu, pw = o["mu"].to_numpy(), o["p_win"].to_numpy()
    rows = [row("MorningPulse rule (|mu|*p_win>=190)", o, mu, np.where(np.abs(mu) * pw >= 190, np.sign(mu), 0.0))]
    for k in specs(d):
        p = o[f"pred::{k}"].to_numpy()
        for thr in (0, 15, 30):
            rows.append(row(f"{k}  |pred|>={thr}", o, p, np.where(np.abs(p) >= thr, np.sign(p), 0.0)))
    # --- combinations with the MorningPulse rule, and sizing
    rule = np.where(np.abs(mu) * pw >= 190, np.sign(mu), 0.0)
    fvg = o["fv_gap"].to_numpy()
    rows.append(row("C1 MP rule & fv_gap agrees", o, mu, np.where(np.sign(fvg) == rule, rule, 0.0)))
    rows.append(row("C2 MP rule & fv_gap disagrees", o, mu, np.where((rule != 0) & (np.sign(fvg) != rule), rule, 0.0)))
    pb = o["pred::1 mu"].to_numpy()
    spread_cost = (o["s10_ask"] - o["s10_bid"]).to_numpy() + FEE / LOT  # ~round-trip cost per MWh at entry spread
    rows.append(row("C3 MP rule & 0.09-bridge move > 2x cost", o, mu, np.where(np.abs(pb) > 2 * spread_cost, rule, 0.0)))
    rows.append(row("C4 MP rule threshold 150", o, mu, np.where(np.abs(mu) * pw >= 150, np.sign(mu), 0.0)))
    rows.append(row("C5 MP rule threshold 250", o, mu, np.where(np.abs(mu) * pw >= 250, np.sign(mu), 0.0)))
    lots = np.clip(np.floor(np.abs(pb) / 15), 0, 3)  # 0 lots below ₹15 expected, then 1..3 lots
    sized = np.sign(pb) * lots
    sp = pnl_for(o, np.sign(sized)) * np.maximum(lots, 0) + FEE * (lots > 1) * 0  # fee already per lot via scaling
    tr = lots > 0
    t_, p_, _ = cluster_t(sp[tr], o["m"].to_numpy()[tr])
    print(f"C6 bridge sizing 1-3 lots (|0.09*mu| per ₹15): trades {int(tr.sum())}, lots {int(lots.sum())}, total ₹{sp.sum():,.0f}, "
          f"per lot ₹{sp.sum() / max(lots.sum(), 1):,.0f}, t={t_:.2f} p={p_:.3f}")
    with pl.Config(tbl_rows=60, tbl_width_chars=200, fmt_str_lengths=45):
        print(pl.DataFrame(rows))
    print("\nCoefficient stability (first / middle / last training fold):")
    for k, cs in coefs.items():
        print(f"  {k:<28}", [cs[0], cs[len(cs) // 2], cs[-1]])
    o.write_parquet(DATA_DIR / "datasets" / "dam_to_mcx_bridge_oof.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
