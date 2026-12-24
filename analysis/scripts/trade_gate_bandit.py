"""Contextual-bandit gate on MorningPulse trades: given the 10:00 context, take the trade (follow sign(mu)) or skip.

Rewards for both actions are known offline (skip = 0, trade = realised 10:00 -> close t+1 PnL at bid/ask, ₹90 fees), so
the bandit reduces to supervised learning of E[PnL | context]; take the trade when the estimate is > 0.
Candidates: days with |mu| * p_win >= 100. Context (oriented by trade direction s = sign(mu) where it has a direction):
  score=|mu|*p_win, s*fv_gap, s*dam_gap, futures level, sin/cos day-of-year, coal days-of-cover and its 7d change, w_k.
Learners (monthly expanding walk-forward from 2025-11, standardised on training data):
  ridge  linear reward model (alpha 20)        logit  L2 logistic win classifier, take if P(win) > 0.5
  tree   depth-2 regression tree on reward (min 15 trades per leaf)
Baselines on the same test months: MorningPulse rule at 190, and "take every candidate".

  uv run python -m analysis.scripts.trade_gate_bandit
"""

from __future__ import annotations

import numpy as np
import polars as pl
import xgboost as xgb

from analysis.scripts.dam_to_mcx_bridge import build as build_bridge, pnl_for
from analysis.scripts.fair_value_snapshots import cluster_t
from prod.tech.coal_stock import coal_features

FIRST_TEST, CAND_SCORE = "2025-11", 100.0
CTX = ["score", "s_fv_gap", "s_dam_gap", "fut_level", "sin_doy", "cos_doy", "coal_days_cover", "coal_days_chg7", "w_k"]


def build() -> pl.DataFrame:
    d = build_bridge()
    coal = coal_features(d["date"]).select("date", "coal_days_cover", "coal_days_chg7")
    d = d.join(coal, on="date", how="left").with_columns(
        (pl.col("mu").abs() * pl.col("p_win")).alias("score"), pl.col("mu").sign().alias("s"),
        pl.col("s10_mid").alias("fut_level"),
        (2 * np.pi * pl.col("date").dt.ordinal_day() / 365.25).sin().alias("sin_doy"),
        (2 * np.pi * pl.col("date").dt.ordinal_day() / 365.25).cos().alias("cos_doy"),
    ).with_columns((pl.col("s") * pl.col("fv_gap")).alias("s_fv_gap"), (pl.col("s") * pl.col("dam_gap")).alias("s_dam_gap"))
    d = d.with_columns(pl.Series("reward", pnl_for(d, d["s"].to_numpy())))
    return d.filter(pl.col("score") >= CAND_SCORE)


def standardise(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = np.nanmean(tr, 0), np.nanstd(tr, 0) + 1e-9
    return np.nan_to_num((tr - mu) / sd), np.nan_to_num((te - mu) / sd)


def logit_fit(X: np.ndarray, y: np.ndarray, lam: float = 5.0, iters: int = 500) -> np.ndarray:
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):  # Newton steps with L2 (intercept unpenalised)
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + lam * np.r_[0, w[1:]]
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def main() -> int:
    d = build()
    months = d["m"].to_numpy()
    X, r = d.select(CTX).to_numpy().astype(float), d["reward"].to_numpy()
    take = {k: np.zeros(d.height, bool) for k in ("ridge", "logit", "tree")}
    test = months >= FIRST_TEST
    last_coefs = None
    for m in sorted(set(months[test])):
        te = months == m
        tr = (months < m) & (d["date"].to_numpy() < np.datetime64(f"{m}-01") - np.timedelta64(2, "D"))
        if tr.sum() < 30:
            take["ridge"][te] = take["logit"][te] = take["tree"][te] = True  # not enough history: take all
            continue
        Ztr, Zte = standardise(X[tr], X[te])
        rc = np.clip(r[tr], *np.percentile(r[tr], [2.5, 97.5]))
        b = np.linalg.solve(Ztr.T @ Ztr + 20.0 * np.eye(Ztr.shape[1]), Ztr.T @ (rc - rc.mean()))
        take["ridge"][te] = (Zte @ b + rc.mean()) > 0
        w = logit_fit(Ztr, (r[tr] > 0).astype(float))
        take["logit"][te] = (1 / (1 + np.exp(-(np.c_[np.ones(te.sum()), Zte] @ w)))) > 0.5
        bst = xgb.train({"max_depth": 2, "eta": 1.0, "min_child_weight": 15, "lambda": 1.0, "verbosity": 0},
                        xgb.DMatrix(X[tr], label=rc), num_boost_round=1)
        take["tree"][te] = bst.predict(xgb.DMatrix(X[te])) > 0
        last_coefs = dict(zip(CTX, b.round(0).tolist()))

    o = d.filter(pl.col("m") >= FIRST_TEST)
    rt, mt = r[test], months[test]

    def summary(name: str, mask: np.ndarray) -> dict:
        p = rt[mask]
        t, pv, _ = cluster_t(p, mt[mask]) if mask.sum() > 5 else (np.nan, np.nan, 0)
        pm = pl.DataFrame({"m": mt[mask], "p": p}).group_by("m").agg(pl.col("p").sum())
        return {"policy": name, "trades": int(mask.sum()), "hit": round(float(np.mean(p > 0)), 3), "total_rs": round(float(p.sum())),
                "avg_rs": round(float(p.mean())) if mask.any() else 0, "t": round(t, 2), "p": round(pv, 3), "pos_m": f"{int((pm['p'] > 0).sum())}/{pm.height}"}

    score = o["score"].to_numpy()
    rows = [summary(f"take all candidates (score>={CAND_SCORE:.0f})", np.ones(len(rt), bool)), summary("MorningPulse rule (score>=190)", score >= 190)]
    rows += [summary(f"bandit gate: {k}", take[k][test]) for k in take]
    rows += [summary(f"rule 190 AND {k} agrees", (score >= 190) & take[k][test]) for k in take]
    print(f"candidates {d.height}, test candidates {len(rt)} ({FIRST_TEST} ->)")
    with pl.Config(tbl_rows=20, tbl_width_chars=200, fmt_str_lengths=40):
        print(pl.DataFrame(rows))
    print("last ridge reward model (₹ per 1 sd of input):", last_coefs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
