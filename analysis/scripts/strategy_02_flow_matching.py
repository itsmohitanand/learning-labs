#!/usr/bin/env python3
"""Strategy 2v2 — Conditional Flow Matching (CFM) Neural Network in Pure JAX.

Learns the FULL conditional distribution p(ΔDAM | x_t) using Rectified / OT Flow Matching
(straight-line path y_t = (1-t)*eps + t*y1, velocity target u = y1 - eps) with a compact,
strongly regularized MLP velocity field + sinusoidal time embedding + AdamW +
chronological internal validation early stopping.

Strictly zero look-ahead:
  - Features: F3 + RTM(t-1 eve/late) + RTM(t, 00-09 IST) + rtm_t_cong_00_09 (cleared ~07:45 IST!)
  - 12 untouched 3-month block walk-forward folds (2024-Q1 -> 2026-Q4)
  - Real L1 Bid/Ask MCX ELECDMBL execution at 10:00 IST -> Close(t+1) & Close(t+2)
  - Pure JAX + Polars + NumPy + XGBoost (ZERO PyTorch, ZERO pandas!)

Outputs:
  - reports/s2v2_flow_matching.md
  - data/mcx/s2v2_cfm_results.json
"""

from __future__ import annotations

import datetime as dt
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_portfolio_and_robustness as spr
import stress_test_s2v2_and_3m as st
import walkforward_3m_all as wf3

jax.config.update("jax_enable_x64", False)  # float32 is 3-4x faster for NN training on CPU!

IEX_DIR = ROOT / "data" / "iex"
TICK_DIR = ROOT / "TickData"
OUT_MD = ROOT / "reports" / "s2v2_flow_matching.md"
OUT_JSON = ROOT / "data" / "mcx" / "s2v2_cfm_results.json"
LOT_MWH = 50.0


def fmt_rs(v: float) -> str:
    s = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{s}₹{abs(v):,.0f}"


# =============================================================================
# Pure-JAX Conditional Flow Matching (OT Straight-Line Velocity Field)
# =============================================================================
def init_mlp(key: jax.Array, in_dim: int, hid: int = 64) -> dict:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    def gl(k, m, n, s=1.0):
        return jax.random.normal(k, (m, n), dtype=jnp.float32) * (s / jnp.sqrt(float(m)))
    return {
        "W1": gl(k1, in_dim, hid, 1.0), "b1": jnp.zeros(hid, jnp.float32),
        "W2": gl(k2, hid, hid, 1.0), "b2": jnp.zeros(hid, jnp.float32),
        "W3": gl(k3, hid, hid, 1.0), "b3": jnp.zeros(hid, jnp.float32),
        "Wo": gl(k4, hid, 1, 0.1), "bo": jnp.zeros(1, jnp.float32),
    }


def time_embed(tau: jnp.ndarray) -> jnp.ndarray:
    # tau: (B, 1) -> (B, 8) sinusoidal embedding
    freqs = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32) * jnp.pi
    ang = tau * freqs[None, :]
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


def layer_norm(h: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mu = jnp.mean(h, axis=-1, keepdims=True)
    var = jnp.mean((h - mu) ** 2, axis=-1, keepdims=True)
    return (h - mu) / jnp.sqrt(var + eps)


def mlp_forward(params: dict, y_t: jnp.ndarray, tau: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    h_in = jnp.concatenate([jnp.clip(y_t, -6.0, 6.0), time_embed(tau), jnp.clip(x, -4.0, 4.0)], axis=-1)
    h1 = jax.nn.silu(layer_norm(h_in @ params["W1"] + params["b1"]))
    h2 = h1 + jax.nn.silu(layer_norm(h1 @ params["W2"] + params["b2"]))
    h3 = h2 + jax.nn.silu(layer_norm(h2 @ params["W3"] + params["b3"]))
    return jnp.clip(h3 @ params["Wo"] + params["bo"], -10.0, 10.0)


def adamw_init(params: dict) -> tuple[dict, dict]:
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return m, v


def adamw_step(params, grads, m, v, step: int, lr: float, wd: float = 3e-3):
    b1, b2, eps = 0.9, 0.999, 1e-8
    m = jax.tree_util.tree_map(lambda mi, gi: b1 * mi + (1.0 - b1) * gi, m, grads)
    v = jax.tree_util.tree_map(lambda vi, gi: b2 * vi + (1.0 - b2) * (gi * gi), v, grads)
    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    def upd(pi, mi, vi):
        return pi * (1.0 - lr * wd) - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + eps)
    params = jax.tree_util.tree_map(upd, params, m, v)
    return params, m, v


def make_train_step(wd: float, x_noise: float):
    def loss_fn(params, y1, x, w, key):
        k1, k2, k3 = jax.random.split(key, 3)
        y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
        tau = jax.random.uniform(k2, y1.shape, dtype=jnp.float32)
        xn = x + x_noise * jax.random.normal(k3, x.shape, dtype=jnp.float32)
        yt = (1.0 - tau) * y0 + tau * y1
        u = y1 - y0
        pred = mlp_forward(params, yt, tau, xn)
        sq = jnp.sum((pred - u) ** 2, axis=-1)
        return jnp.sum(w * sq) / (jnp.sum(w) + 1e-8)

    val_and_grad = jax.value_and_grad(loss_fn)

    @jax.jit
    def step_fn(params, m, v, y1, x, w, key, step_idx, lr):
        loss, grads = val_and_grad(params, y1, x, w, key)
        params, m, v = adamw_step(params, grads, m, v, step_idx, lr, wd)
        return params, m, v, loss

    @jax.jit
    def val_loss_fn(params, y1, x, key):
        # Deterministic 4-point tau grid for low-variance validation loss!
        k1 = key
        y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
        tot = 0.0
        for tv in (0.15, 0.40, 0.65, 0.90):
            tau = jnp.full_like(y1, tv)
            yt = (1.0 - tau) * y0 + tau * y1
            pred = mlp_forward(params, yt, tau, x)
            tot = tot + jnp.mean((pred - (y1 - y0)) ** 2)
        return tot * 0.25

    return step_fn, val_loss_fn


@jax.jit
def sample_cfm_heun(params: dict, x_te: jnp.ndarray, eps: jnp.ndarray) -> jnp.ndarray:
    """Integrate dy/dtau = v_theta(y, tau, x) from tau=0 -> 1 via Heun RK2 (20 steps).
    x_te: (N, D), eps: (N, S, 1) -> returns (N, S) standardized samples.
    """
    N, S, _ = eps.shape
    D = x_te.shape[1]
    x_rep = jnp.broadcast_to(x_te[:, None, :], (N, S, D)).reshape(N * S, D)
    y = eps.reshape(N * S, 1)
    n_steps = 20
    dt_s = 1.0 / n_steps

    def body(i, yc):
        t0 = jnp.full_like(yc, i * dt_s)
        t1 = jnp.full_like(yc, (i + 1) * dt_s)
        v1 = mlp_forward(params, yc, t0, x_rep)
        yp = yc + dt_s * v1
        v2 = mlp_forward(params, yp, t1, x_rep)
        return yc + 0.5 * dt_s * (v1 + v2)

    y_out = jax.lax.fori_loop(0, n_steps, body, y)
    return jnp.clip(y_out, -6.0, 6.0).reshape(N, S)


def fit_predict_cfm_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    step_fn,
    val_loss_fn,
    seed: int = 42,
    n_steps: int = 900,
    n_samples: int = 128,
    n_ens: int = 3,
    hid: int = 64,
) -> np.ndarray:
    """Train an ensemble of `n_ens` small CFM networks with internal chronological early stopping.
    Returns (N_te, n_ens * n_samples) predicted samples in ORIGINAL Rs/MWh scale!
    """
    # Standardize STRICTLY on training window (weighted mean/std)
    ws = w_tr / (np.sum(w_tr) + 1e-12)
    x_mu = np.sum(ws[:, None] * X_tr, axis=0)
    x_sd = np.sqrt(np.sum(ws[:, None] * (X_tr - x_mu) ** 2, axis=0)) + 1e-6
    y_mu = float(np.sum(ws * y_tr))
    y_sd = float(np.sqrt(np.sum(ws * (y_tr - y_mu) ** 2))) + 1e-6

    Xtr_s = np.clip((X_tr - x_mu) / x_sd, -4.0, 4.0).astype(np.float32)
    Xte_s = np.clip((X_te - x_mu) / x_sd, -4.0, 4.0).astype(np.float32)
    ytr_s = np.clip((y_tr - y_mu) / y_sd, -5.0, 5.0).astype(np.float32)[:, None]
    wtr_f = w_tr.astype(np.float32)

    # Chronological 85/15 split for checkpoint selection (ZERO future leakage!)
    cut = int(len(ytr_s) * 0.85)
    Xf, yf, wf = jnp.asarray(Xtr_s[:cut]), jnp.asarray(ytr_s[:cut]), jnp.asarray(wtr_f[:cut])
    Xv, yv = jnp.asarray(Xtr_s[cut:]), jnp.asarray(ytr_s[cut:])
    Xte_j = jnp.asarray(Xte_s)
    in_dim = X_tr.shape[1] + 1 + 8

    all_samps = []
    for ei in range(n_ens):
        key = jax.random.PRNGKey(seed * 100 + ei * 17)
        ki, kt, kv, ks = jax.random.split(key, 4)
        params = init_mlp(ki, in_dim, hid=hid)
        m, v = adamw_init(params)
        best_vl = 1e9
        best_params = params
        for s in range(1, n_steps + 1):
            kt, sk = jax.random.split(kt)
            lr = float(3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * s / n_steps))))
            # Mini-batch (256) for speed + implicit regularization
            bs = min(256, int(Xf.shape[0]))
            bi = jax.random.randint(sk, (bs,), 0, Xf.shape[0])
            params, m, v, _ = step_fn(params, m, v, yf[bi], Xf[bi], wf[bi], sk, s, lr)
            if s % 75 == 0 or s == n_steps:
                vl = float(val_loss_fn(params, yv, Xv, kv))
                if vl < best_vl:
                    best_vl = vl
                    best_params = params
        # Sample full distribution per test day
        eps = jax.random.normal(ks, (X_te.shape[0], n_samples, 1), dtype=jnp.float32)
        samps = np.asarray(sample_cfm_heun(best_params, Xte_j, eps), dtype=np.float64)
        all_samps.append(samps * y_sd + y_mu)

    return np.concatenate(all_samps, axis=1)


def crps_from_samples(samples: np.ndarray, y_true: np.ndarray) -> float:
    """Fast empirical CRPS = E|X - y| - 0.5 * E|X - X'| (subsampled pairs for O(N*S) speed)."""
    N, S = samples.shape
    t1 = np.mean(np.abs(samples - y_true[:, None]), axis=1)
    # Use sorted exact formula for E|X - X'| = (2 / S^2) * sum_i (2i - S + 1) * x_(i)
    xs = np.sort(samples, axis=1)
    coef = (2.0 * np.arange(S) - S + 1.0)[None, :]
    t2 = np.sum(coef * xs, axis=1) / (S * S)
    return float(np.mean(t1 - t2))


def load_mcx_1000_panel() -> pl.DataFrame:
    """Load Rank 1 snapshots at 10:00 IST (before 11:30 shock!), 11:55, Close(t+1), Close(t+2)."""
    rows = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            exp, fn, tkr = sorted((spr.parse_expiry(Path(n).name.replace(".csv", "")), n, Path(n).name.replace(".csv", "")) for n in names)[0]
            raw = zf.read(fn)
            if not raw:
                continue
            d = (
                pl.read_csv(io.BytesIO(raw), schema_overrides={"Date": pl.String, "Time": pl.String, "BuyPrice": pl.Float64, "SellPrice": pl.Float64})
                .filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
                .with_columns((pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int64)).alias("mn"))
            )
            if d.height < 20:
                continue
            dd, mm, yy = d["Date"][0].split("/")
            td = dt.date(int(yy), int(mm), int(dd))
            def snap(t0: int, t1: int) -> tuple[float, float]:
                sub = d.filter((pl.col("mn") >= t0) & (pl.col("mn") <= t1))
                return (float(sub["BuyPrice"][-1]), float(sub["SellPrice"][-1])) if not sub.is_empty() else (float("nan"), float("nan"))
            b10, a10 = snap(9 * 60 + 30, 10 * 60 + 15)
            cb, ca = snap(21 * 60, 23 * 60 + 59)
            rows.append({
                "date": td, "ticker": tkr, "expiry": exp,
                "in_deliv": (td.year, td.month) == (exp.year, exp.month) and td < exp,
                "b10": b10, "a10": a10, "cb": cb, "ca": ca, "close_mid": 0.5 * (cb + ca),
            })
    return (
        pl.DataFrame(rows)
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("date").shift(-1).over("ticker").alias("d_p1"),
            pl.col("cb").shift(-1).over("ticker").alias("p1_cb"),
            pl.col("ca").shift(-1).over("ticker").alias("p1_ca"),
            pl.col("date").shift(-2).over("ticker").alias("d_p2"),
            pl.col("cb").shift(-2).over("ticker").alias("p2_cb"),
            pl.col("ca").shift(-2).over("ticker").alias("p2_ca"),
        )
        .sort("date")
    )


def eval_mcx_rule(mcx_j: pl.DataFrame, mask_fn, exit_kind: str = "p1_close") -> dict:
    xb, xa, xd = ("p1_cb", "p1_ca", "d_p1") if exit_kind == "p1_close" else ("p2_cb", "p2_ca", "d_p2")
    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    pnls, dts, qlist = [], [], []
    lx = dt.date(1900, 1, 1)
    for r in mcx_j.sort("date").iter_rows(named=True):
        if not r["in_deliv"] or r["date"] <= lx or r[xd] is None:
            continue
        side = mask_fn(r)
        if side == 0:
            continue
        vals = [r["b10"], r["a10"], r[xb], r[xa]]
        if not all(v is not None and np.isfinite(v) for v in vals):
            continue
        ep = r["a10"] if side > 0 else r["b10"]
        xp = r[xb] if side > 0 else r[xa]
        fee = spr.exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep)
        pnls.append(side * (xp - ep) * LOT_MWH - fee)
        dts.append(r["date"])
        qlist.append(wf3.qtr_label(r["date"]))
        lx = r[xd]
    if len(pnls) < 3:
        return {"n": len(pnls), "net": 0.0, "avg_mwh": 0.0, "wr": 0.0, "pf": 0.0, "t": 0.0, "dd": 0.0, "pos_q": 0, "l6m": 0.0, "l3m": 0.0}
    a = np.array(pnls, dtype=np.float64)
    c = np.cumsum(a)
    pk = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    mdd = float(np.min(c - pk))
    pf = float(a[a > 0].sum() / (abs(a[a < 0].sum()) + 1e-9))
    ts = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)) + 1e-9))
    qv = {q: sum(p for p, ql in zip(pnls, qlist) if ql == q) for q in qtrs}
    pos_q = sum(1 for q in qtrs if qv[q] > 0)
    l6 = float(sum(p for p, d in zip(pnls, dts) if d >= dt.date(2026, 6, 19)))
    l3 = float(sum(p for p, d in zip(pnls, dts) if d >= dt.date(2026, 9, 18)))
    return {
        "n": len(a), "net": round(float(a.sum()), 0), "avg_mwh": round(float(a.mean() / LOT_MWH), 2),
        "wr": round(float((a > 0).mean() * 100.0), 1), "pf": round(pf, 2), "t": round(ts, 2),
        "dd": round(mdd, 0), "pos_q": pos_q, "l6m": round(l6, 0), "l3m": round(l3, 0),
    }


def main() -> int:
    t0 = time.time()
    print("Loading 15-min IEX + building strictly causal 00-09 IST + congestion feature table...")
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")

    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    # Add morning RTM(00-09) congestion count (verified 4.7-yr -Rs 180/MWh, p=0.012!)
    rcong09 = (
        rtm15.filter(pl.col("block_idx") <= 35)
        .group_by("date")
        .agg(pl.col("is_cong").sum().cast(pl.Float64).alias("rtm_t_cong_00_09"))
    )
    df_s2 = df_s2.join(rcong09, on="date", how="left").with_columns(pl.col("rtm_t_cong_00_09").fill_null(0.0)).sort("date")
    cols_09 = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09"]
    cal_cols = groups["F0_cal"]

    print(f"Features: {len(cols_09)} (strictly <= 09:00 IST + rtm_t_cong_00_09)")
    print("1/3 Running baseline XGB + JAX Ridge EW365 (12 untouched 3-month blocks)...")
    p_base, ov_base, _ = st.run_3m_block_wf(df_s2, cols_09, cal_cols, roll_days=None)
    base_map = {r["date"]: r for r in p_base.iter_rows(named=True)}

    print("2/3 Training Conditional Flow Matching (3-net ensemble x 128 samples) across 12 untouched 3m blocks...")
    X_all = df_s2.select(cols_09).to_numpy().astype(np.float64)
    y_all = df_s2["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df_s2["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    test_qtrs = sorted(set(q for q in qtrs if q >= "2024-Q1"))

    step_fn, val_loss_fn = make_train_step(wd=3e-3, x_noise=0.05)

    cfm_rows = []
    all_samps_list, all_y_list, all_mu_list, all_sd_list = [], [], [], []
    all_p_xgb, all_p_jax, all_p_cal, all_dates = [], [], [], []

    for qi, q in enumerate(test_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = d_ord < qs.toordinal()
        te = qtrs == q
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        samps = fit_predict_cfm_fold(
            X_all[tr], y_all[tr], w_ew, X_all[te],
            step_fn, val_loss_fn, seed=42 + qi, n_steps=900, n_samples=128, n_ens=3, hid=64,
        )
        mu = samps.mean(axis=1)
        sd = samps.std(axis=1)
        p10, p25, p50, p75, p90 = np.percentile(samps, [10, 25, 50, 75, 90], axis=1)
        p_pos = (samps > 0).mean(axis=1)
        yt = y_all[te]
        te_dates = [dates[i] for i in np.nonzero(te)[0]]
        for j, d in enumerate(te_dates):
            br = base_map[d]
            all_dates.append(d)
            all_y_list.append(float(yt[j]))
            all_mu_list.append(float(mu[j]))
            all_sd_list.append(float(sd[j]))
            all_p_xgb.append(float(br["yhat_xgb"]))
            all_p_jax.append(float(br["yhat_jax"]))
            all_p_cal.append(float(br["yhat_cal"]))
            cfm_rows.append({
                "date": d, "y_true": float(yt[j]),
                "cfm_mu": float(mu[j]), "cfm_sd": float(sd[j]),
                "cfm_p10": float(p10[j]), "cfm_p25": float(p25[j]),
                "cfm_p50": float(p50[j]), "cfm_p75": float(p75[j]), "cfm_p90": float(p90[j]),
                "cfm_p_pos": float(p_pos[j]),
                "xgb": float(br["yhat_xgb"]), "jax": float(br["yhat_jax"]),
                "cal": float(br["yhat_cal"]), "xr_blend": float(br["yhat_blend"]),
            })
        all_samps_list.append(samps)
        print(f"  [{qi+1:2d}/12] {q} done (n={te.sum()}, R²_cfm={1-np.sum((yt-mu)**2)/(np.sum((yt-yt.mean())**2)+1e-9):+.3f}, mean_sd=₹{sd.mean():.0f}, {time.time()-t0:.1f}s)", flush=True)

    S_all = np.concatenate(all_samps_list, axis=0)
    yt = np.array(all_y_list)
    mu_c = np.array(all_mu_list)
    sd_c = np.array(all_sd_list)
    px = np.array(all_p_xgb)
    pj = np.array(all_p_jax)
    pc = np.array(all_p_cal)
    p_xr = 0.5 * (px + pj)
    p_3w = (px + pj + mu_c) / 3.0
    p_xc = 0.5 * (px + mu_c)

    def m_stats(pred):
        r2 = 1.0 - float(np.sum((yt - pred) ** 2)) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
        ic = float(np.corrcoef(yt, pred)[0, 1])
        mae = float(np.mean(np.abs(yt - pred)))
        dr = float(np.mean(np.sign(yt) == np.sign(pred)) * 100.0)
        ry, rp = yt - pc, pred - pc
        rr2 = 1.0 - float(np.sum((ry - rp) ** 2)) / (float(np.sum((ry - ry.mean()) ** 2)) + 1e-9)
        ric = float(np.corrcoef(ry, rp)[0, 1])
        m26 = np.array([d.year == 2026 for d in all_dates])
        rr2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
        return {"r2": round(r2, 3), "ic": round(ic, 3), "mae": round(mae, 1), "dir": round(dr, 1), "res_r2": round(rr2, 3), "res_ic": round(ric, 3), "res_r2_26": round(rr2_26, 3)}

    f_metrics = {
        "JAX Ridge EW365": m_stats(pj),
        "XGBoost (reg d=3)": m_stats(px),
        "CFM Flow Matching (mean)": m_stats(mu_c),
        "CFM Flow Matching (p50)": m_stats(np.array([r["cfm_p50"] for r in cfm_rows])),
        "2-Way Blend (XGB+Ridge)": m_stats(p_xr),
        "2-Way Blend (XGB+CFM)": m_stats(p_xc),
        "3-Way Blend (XGB+Ridge+CFM)": m_stats(p_3w),
    }

    # Uncertainty Calibration!
    p10_a = np.array([r["cfm_p10"] for r in cfm_rows])
    p25_a = np.array([r["cfm_p25"] for r in cfm_rows])
    p75_a = np.array([r["cfm_p75"] for r in cfm_rows])
    p90_a = np.array([r["cfm_p90"] for r in cfm_rows])
    cov80 = float(np.mean((yt >= p10_a) & (yt <= p90_a)) * 100.0)
    cov50 = float(np.mean((yt >= p25_a) & (yt <= p75_a)) * 100.0)
    abs_err_c = np.abs(yt - mu_c)
    abs_err_xr = np.abs(yt - p_xr)
    rho_err_c, p_err_c = stats.spearmanr(sd_c, abs_err_c)
    rho_err_xr, p_err_xr = stats.spearmanr(sd_c, abs_err_xr)
    crps = crps_from_samples(S_all, yt)

    # Check quantile error buckets!
    q_edges = np.quantile(sd_c, [0.0, 0.25, 0.5, 0.75, 1.0])
    unc_buckets = []
    for k in range(4):
        mk = (sd_c >= q_edges[k]) & (sd_c <= q_edges[k + 1] + (1e-6 if k == 3 else 0.0))
        unc_buckets.append({
            "q": f"Q{k+1}", "sd_mean": round(float(sd_c[mk].mean()), 0),
            "mae_cfm": round(float(abs_err_c[mk].mean()), 0),
            "mae_xr": round(float(abs_err_xr[mk].mean()), 0),
        })

    print("3/3 Running MCX ELECDMBL 10:00 IST real L1 Bid/Ask backtest with uncertainty gating...")
    pred_df = pl.DataFrame(cfm_rows).with_columns(
        ((pl.col("xgb") + pl.col("jax") + pl.col("cfm_mu")) / 3.0).alias("p_3w"),
        (pl.col("cfm_mu") / (pl.col("cfm_sd") + 1e-6)).alias("z_cfm"),
        (pl.col("xr_blend") / (pl.col("cfm_sd") + 1e-6)).alias("z_xr"),
        (pl.col("p_3w") if False else (((pl.col("xgb") + pl.col("jax") + pl.col("cfm_mu")) / 3.0) / (pl.col("cfm_sd") + 1e-6))).alias("z_3w"),
        pl.max_horizontal(pl.col("cfm_p_pos"), 1.0 - pl.col("cfm_p_pos")).alias("prob_win"),
    )
    mcx_j = load_mcx_1000_panel().join(pred_df, on="date", how="inner").sort("date")

    def sgn(v):
        return 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)

    rules = [
        ("XGB+Ridge |ŷ|≥350 → P1", lambda r: sgn(r["xr_blend"]) if abs(r["xr_blend"]) >= 350 else 0, "p1_close"),
        ("CFM mean |μ|≥350 → P1", lambda r: sgn(r["cfm_mu"]) if abs(r["cfm_mu"]) >= 350 else 0, "p1_close"),
        ("3-Way Blend |ŷ|≥350 → P1", lambda r: sgn(r["p_3w"]) if abs(r["p_3w"]) >= 350 else 0, "p1_close"),
        ("CFM Unc-Gated |μ/σ|≥0.8 → P1", lambda r: sgn(r["cfm_mu"]) if abs(r["z_cfm"]) >= 0.8 and abs(r["cfm_mu"]) >= 250 else 0, "p1_close"),
        ("CFM Unc-Gated |μ/σ|≥1.0 → P1", lambda r: sgn(r["cfm_mu"]) if abs(r["z_cfm"]) >= 1.0 else 0, "p1_close"),
        ("3-Way+CFM σ |ŷ/σ|≥0.8 → P1", lambda r: sgn(r["p_3w"]) if abs(r["z_3w"]) >= 0.8 and abs(r["p_3w"]) >= 250 else 0, "p1_close"),
        ("3-Way+CFM σ |ŷ/σ|≥1.0 → P1", lambda r: sgn(r["p_3w"]) if abs(r["z_3w"]) >= 1.0 else 0, "p1_close"),
        ("3-Way+Prob≥0.75 → P1", lambda r: sgn(r["p_3w"]) if r["prob_win"] >= 0.75 and abs(r["p_3w"]) >= 250 else 0, "p1_close"),
        ("XGB+Ridge |ŷ|≥350 → P2", lambda r: sgn(r["xr_blend"]) if abs(r["xr_blend"]) >= 350 else 0, "p2_close"),
        ("CFM mean |μ|≥350 → P2", lambda r: sgn(r["cfm_mu"]) if abs(r["cfm_mu"]) >= 350 else 0, "p2_close"),
        ("3-Way Blend |ŷ|≥350 → P2", lambda r: sgn(r["p_3w"]) if abs(r["p_3w"]) >= 350 else 0, "p2_close"),
        ("3-Way+CFM σ |ŷ/σ|≥0.8 → P2", lambda r: sgn(r["p_3w"]) if abs(r["z_3w"]) >= 0.8 and abs(r["p_3w"]) >= 250 else 0, "p2_close"),
        ("3-Way+CFM σ |ŷ/σ|≥1.0 → P2", lambda r: sgn(r["p_3w"]) if abs(r["z_3w"]) >= 1.0 else 0, "p2_close"),
        ("3-Way+Prob≥0.75 → P2", lambda r: sgn(r["p_3w"]) if r["prob_win"] >= 0.75 and abs(r["p_3w"]) >= 250 else 0, "p2_close"),
    ]
    mcx_res = {lbl: eval_mcx_rule(mcx_j, fn, ex) for lbl, fn, ex in rules}

    # Write report
    lines = [
        "# Strategy 2v2 — Conditional Flow Matching (CFM) Neural Network & Uncertainty Study",
        "",
        f"- **Generated:** `{dt.datetime.now().strftime('%Y-%m-%d %H:%M IST')}` (runtime `{time.time()-t0:.1f}s`, pure JAX `float32`, zero PyTorch/pandas).",
        f"- **Features (`{len(cols_09)}`):** `F3_base` + `RTM(t−1 eve/late)` + `RTM(t, 00–09 IST)` + **`rtm_t_cong_00_09`** (all cleared by `~07:45 IST`, 2h+ before `10:00` entry!).",
        "- **Architecture:** 3-seed ensemble of residual SiLU MLP velocity fields (`hid=64`, 8-dim sinusoidal `τ` embedding, AdamW `wd=3e-3`, input noise `0.05`, chronological 85/15 early stopping per quarterly fold, 20-step Heun RK2 ODE sampler, `3×128 = 384` samples/day).",
        "",
        "## 1. Strict 3-Month Block Walk-Forward Forecast Skill (`2024-Q1 → 2026-Q4`, `n=1,084`)",
        "",
        "| Model | R² | IC | MAE ₹ | Dir% | `res_R²` | `res_IC` | `2026 res_R²` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, m in f_metrics.items():
        lines.append(f"| **{lbl}** | {m['r2']:+.3f} | {m['ic']:+.3f} | {m['mae']:.1f} | {m['dir']:.1f}% | **{m['res_r2']:+.3f}** | {m['res_ic']:+.3f} | **{m['res_r2_26']:+.3f}** |")

    lines.extend([
        "",
        "## 2. Flow Matching Uncertainty Calibration (`384` Samples / Day, OOS)",
        "",
        f"- **Empirical `CRPS`:** **`₹{crps:.1f}/MWh`**",
        f"- **80% Interval Coverage (`p10–p90`):** **`{cov80:.1f}%`** *(ideal = `80.0%`)*",
        f"- **50% Interval Coverage (`p25–p75`):** **`{cov50:.1f}%`** *(ideal = `50.0%`)*",
        f"- **Does `σ_cfm` know when error is big?** `Spearman(σ_cfm, |y − μ_cfm|)` = **`{rho_err_c:+.3f}` (`p = {p_err_c:.2e}`)** | `Spearman(σ_cfm, |y − XGB/Ridge|)` = **`{rho_err_xr:+.3f}` (`p = {p_err_xr:.2e}`)**!",
        "",
        "| Uncertainty Quartile (`σ_cfm`) | Mean `σ_cfm` ₹ | Actual MAE (CFM) ₹ | Actual MAE (XGB+Ridge) ₹ |",
        "|---|---:|---:|---:|",
    ])
    for b in unc_buckets:
        lines.append(f"| `{b['q']}` | ₹{b['sd_mean']:.0f} | ₹{b['mae_cfm']:.0f} | ₹{b['mae_xr']:.0f} |")

    lines.extend([
        "",
        "## 3. MCX `ELECDMBL` Real L1 Bid/Ask Backtest (`10:00 IST` Entry, 1 Lot = 50 MWh, `.over('ticker')` Fixed)",
        "",
        "| Rule | n | Net ₹ | Avg ₹/MWh | WR% | PF | t-stat | MaxDD ₹ | Pos Q | Last 6M ₹ | Last 3M ₹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lbl, r in mcx_res.items():
        lines.append(
            f"| **{lbl}** | {r['n']} | **{fmt_rs(r['net'])}** | {r['avg_mwh']:+.2f} | {r['wr']:.1f}% | "
            f"{r['pf']:.2f} | {r['t']:+.2f} | {fmt_rs(r['dd'])} | {r['pos_q']}/6 | {fmt_rs(r['l6m'])} | {fmt_rs(r['l3m'])} |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(json.dumps({
        "forecast_metrics": f_metrics,
        "calibration": {"crps": round(crps, 1), "cov80": round(cov80, 1), "cov50": round(cov50, 1), "rho_err_cfm": round(float(rho_err_c), 3), "p_err_cfm": float(p_err_c), "rho_err_xr": round(float(rho_err_xr), 3), "p_err_xr": float(p_err_xr), "buckets": unc_buckets},
        "mcx_rules": mcx_res,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_MD} and {OUT_JSON}")
    print("\n".join(lines[6:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
