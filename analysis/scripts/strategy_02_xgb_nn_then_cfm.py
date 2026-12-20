#!/usr/bin/env python3
"""Two-Stage Pipeline: Stage 1 = XGBoost + JAX MLP (NN), Stage 2 = Low-Dim CFM on Output ONLY.

Why this fixes Residual CFM's 56-feature overfitting:
  - Stage 1 (strict expanding quarterly OOF, 2023-Q1 -> 2026-Q4):
      * Regularized XGBoost (d=3) -> y_xgb
      * Compact 5-seed LayerNorm SiLU MLP regressor (pure JAX) -> y_nn
      * Point blend: y_s1 = 0.5 * (y_xgb + y_nn)
  - Stage 2 (5-seed pure-JAX CFM conditioned ONLY on 4 low-dim outputs — NO 53 raw features!):
      z_t = [y_xgb, y_nn, |y_xgb - y_nn|, trailing_14d_std_dDAM]
      * (A) Direct Low-Dim CFM:   p(y | z_t)
      * (B) Residual Low-Dim CFM: y = y_s1 + r,  r ~ p(r | z_t)

Evaluated strictly on the EXACT same 12 untouched 3m blocks (2024-Q1 -> 2026-Q4)
on `+ Lean4 Prevruns (53f)`, real L1 Bid/Ask MCX ELECDMBL @ 10:00 IST -> P1/P2.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_02_flow_matching as sfm
import strategy_02_residual_cfm as src
import stress_test_s2v2_and_3m as st
import test_full_prevruns_weather as tfw
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"
OUT_MD = ROOT / "reports" / "s2v2_xgb_nn_then_cfm.md"


def fmt_rs(v: float) -> str:
    s = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{s}₹{abs(v):,.0f}"


# =============================================================================
# Stage 1 NN Regressor (Compact LayerNorm SiLU MLP in Pure JAX, float32)
# =============================================================================
def init_reg_mlp(key: jax.Array, in_dim: int, hid: int = 48) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    def gl(k, m, n, s=1.0):
        return jax.random.normal(k, (m, n), dtype=jnp.float32) * (s / jnp.sqrt(float(m)))
    return {
        "W1": gl(k1, in_dim, hid, 1.0), "b1": jnp.zeros(hid, jnp.float32),
        "W2": gl(k2, hid, hid, 1.0), "b2": jnp.zeros(hid, jnp.float32),
        "Wo": gl(k3, hid, 1, 0.1), "bo": jnp.zeros(1, jnp.float32),
    }


def reg_forward(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    h1 = jax.nn.silu(sfm.layer_norm(jnp.clip(x, -4.0, 4.0) @ params["W1"] + params["b1"]))
    h2 = h1 + jax.nn.silu(sfm.layer_norm(h1 @ params["W2"] + params["b2"]))
    return jnp.clip(h2 @ params["Wo"] + params["bo"], -6.0, 6.0)


def make_reg_step(wd: float = 1e-2, x_noise: float = 0.08):
    def loss_fn(params, y, x, w, key):
        xn = x + x_noise * jax.random.normal(key, x.shape, dtype=jnp.float32)
        pred = reg_forward(params, xn)
        sq = jnp.sum((pred - y) ** 2, axis=-1)
        return jnp.sum(w * sq) / (jnp.sum(w) + 1e-8)

    vg = jax.value_and_grad(loss_fn)

    @jax.jit
    def step_fn(params, m, v, y, x, w, key, step_i, lr):
        loss, grads = vg(params, y, x, w, key)
        return (*sfm.adamw_step(params, grads, m, v, step_i, lr, wd), loss)

    @jax.jit
    def val_fn(params, y, x):
        return jnp.mean((reg_forward(params, x) - y) ** 2)

    return step_fn, val_fn


def fit_predict_nn_reg(X_tr, y_tr, w_tr, X_te, step_fn, val_fn, seed: int, n_ens: int = 5, n_steps: int = 500) -> np.ndarray:
    ws = w_tr / (np.sum(w_tr) + 1e-12)
    x_mu = np.sum(ws[:, None] * X_tr, axis=0)
    x_sd = np.sqrt(np.sum(ws[:, None] * (X_tr - x_mu) ** 2, axis=0)) + 1e-6
    y_mu = float(np.sum(ws * y_tr))
    y_sd = float(np.sqrt(np.sum(ws * (y_tr - y_mu) ** 2))) + 1e-6
    Xtr_s = np.clip((X_tr - x_mu) / x_sd, -4.0, 4.0).astype(np.float32)
    Xte_s = np.clip((X_te - x_mu) / x_sd, -4.0, 4.0).astype(np.float32)
    ytr_s = np.clip((y_tr - y_mu) / y_sd, -5.0, 5.0).astype(np.float32)[:, None]
    cut = int(len(ytr_s) * 0.85)
    Xf, yf, wf = jnp.asarray(Xtr_s[:cut]), jnp.asarray(ytr_s[:cut]), jnp.asarray(w_tr[:cut].astype(np.float32))
    Xv, yv = jnp.asarray(Xtr_s[cut:]), jnp.asarray(ytr_s[cut:])
    Xte_j = jnp.asarray(Xte_s)
    preds = []
    for ei in range(n_ens):
        key = jax.random.PRNGKey(seed * 97 + ei * 31)
        ki, kt = jax.random.split(key)
        p = init_reg_mlp(ki, X_tr.shape[1], hid=48)
        m, v = sfm.adamw_init(p)
        best_vl, best_p = 1e9, p
        for s in range(1, n_steps + 1):
            kt, sk = jax.random.split(kt)
            lr = float(3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * s / n_steps))))
            bi = jax.random.randint(sk, (min(256, int(Xf.shape[0])),), 0, Xf.shape[0])
            p, m, v, _ = step_fn(p, m, v, yf[bi], Xf[bi], wf[bi], sk, s, lr)
            if s % 50 == 0 or s == n_steps:
                vl = float(val_fn(p, yv, Xv))
                if vl < best_vl:
                    best_vl, best_p = vl, p
        preds.append(np.asarray(reg_forward(best_p, Xte_j), dtype=np.float64).squeeze(-1) * y_sd + y_mu)
    return np.mean(preds, axis=0)


def main() -> int:
    t0 = time.time()
    wx = tfw.load_psp_weighted_wx()
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")

    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    rc = rtm15.filter(pl.col("block_idx") <= 35).group_by("date").agg(pl.col("is_cong").sum().cast(pl.Float64).alias("rtm_t_cong_00_09"))
    df_j = df_s2.join(rc, on="date", how="left").join(wx, on="date", how="left").sort("date")
    # Causal trailing 14d realized volatility of DAM daily change (strictly known on day t!)
    df_j = df_j.with_columns(
        (pl.col("dam_chg_1d").rolling_std(window_size=14, min_samples=5)).fill_null(500.0).alias("vol14_ddam")
    )
    base_cols = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09"]
    cols = base_cols + ["df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17"]
    cal_cols = groups["F0_cal"]
    for c in cols:
        df_j = df_j.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    print(f"1/3 Building strict OOF Stage-1 (XGBoost + 5-seed JAX MLP NN) on {len(cols)}f (2023-Q1 -> 2026-Q4)...")
    X_all = df_j.select(cols).to_numpy().astype(np.float64)
    X_cal = df_j.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df_j["target_delta_dam"].to_numpy().astype(np.float64)
    vol14 = df_j["vol14_ddam"].to_numpy().astype(np.float64)
    dates = df_j["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    reg_step, reg_val = make_reg_step(wd=1e-2, x_noise=0.08)

    s1_rows = []
    for qi, q in enumerate(sorted(set(q for q in qtrs if q >= "2023-Q1"))):
        qs, _ = wf3.qtr_bounds(q)
        tr = d_ord < qs.toordinal()
        te = qtrs == q
        if tr.sum() < 180 or te.sum() == 0:
            continue
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        pc = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_cal[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_cal[te]), 30.0))
        pr = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_all[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_all[te]), 15.0))
        px = st.fit_predict_xgb(X_all[tr].astype(np.float32), y_all[tr].astype(np.float32), w_ew.astype(np.float32), X_all[te].astype(np.float32))
        pn = fit_predict_nn_reg(X_all[tr], y_all[tr], w_ew, X_all[te], reg_step, reg_val, seed=31 + qi, n_ens=5, n_steps=500)
        for j, i in enumerate(np.nonzero(te)[0]):
            s1_rows.append({
                "date": dates[i], "qtr": q, "y_true": float(y_all[i]),
                "y_cal": float(pc[j]), "y_ridge": float(pr[j]),
                "y_xgb": float(px[j]), "y_nn": float(pn[j]),
                "y_xn": 0.5 * (float(px[j]) + float(pn[j])),
                "y_xnr": (float(px[j]) + float(pn[j]) + float(pr[j])) / 3.0,
                "dis": abs(float(px[j]) - float(pn[j])),
                "vol14": float(vol14[i]),
            })
    s1 = pl.DataFrame(s1_rows).sort("date")
    print(f"    Stage-1 OOF complete: {s1.height} rows ({time.time()-t0:.1f}s)")

    # Stage 2: LOW-DIM CFM conditioned ONLY on z = [y_xgb, y_nn, |y_xgb - y_nn|, vol14] (4 features!)
    print("2/3 Training Stage-2 Low-Dim 5-seed CFM (4 inputs ONLY: [y_xgb, y_nn, dis, vol14]) across 12 untouched 3m blocks...")
    Z = s1.select(["y_xgb", "y_nn", "dis", "vol14"]).to_numpy().astype(np.float64)
    yt_all = s1["y_true"].to_numpy().astype(np.float64)
    yxn_all = s1["y_xn"].to_numpy().astype(np.float64)
    yc_all = s1["y_cal"].to_numpy().astype(np.float64)
    r_all = yt_all - yxn_all
    d_all = s1["date"].to_list()
    q_all = s1["qtr"].to_numpy()
    do_all = np.array([d.toordinal() for d in d_all], dtype=np.float64)
    test_qtrs = sorted(set(q for q in q_all if q >= "2024-Q1"))

    cfm_step, cfm_val = sfm.make_train_step(wd=3e-3, x_noise=0.03)
    out_rows = []
    Sd_list, Sr_list, yt_l, yx_l, yn_l, yr_l, yxn_l, yc_l, dt_l = [], [], [], [], [], [], [], [], []

    for qi, q in enumerate(test_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = do_all < qs.toordinal()
        te = q_all == q
        age = do_all[tr].max() - do_all[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        # (A) Direct low-dim CFM: p(y | z_t)
        sd_samps = sfm.fit_predict_cfm_fold(Z[tr], yt_all[tr], w_ew, Z[te], cfm_step, cfm_val, seed=201 + qi, n_steps=800, n_samples=128, n_ens=5, hid=32)
        # (B) Residual low-dim CFM: y = y_xn + r, r ~ p(r | z_t)
        sr_samps = yxn_all[te][:, None] + sfm.fit_predict_cfm_fold(Z[tr], r_all[tr], w_ew, Z[te], cfm_step, cfm_val, seed=501 + qi, n_steps=800, n_samples=128, n_ens=5, hid=32)

        Sd_list.append(sd_samps)
        Sr_list.append(sr_samps)
        for j, i in enumerate(np.nonzero(te)[0]):
            dt_l.append(d_all[i]); yt_l.append(float(yt_all[i])); yc_l.append(float(yc_all[i]))
            yx_l.append(float(s1["y_xgb"][int(i)])); yn_l.append(float(s1["y_nn"][int(i)]))
            yr_l.append(float(s1["y_ridge"][int(i)])); yxn_l.append(float(yxn_all[i]))
            out_rows.append({
                "date": d_all[i], "y_true": float(yt_all[i]),
                "y_xgb": float(s1["y_xgb"][int(i)]), "y_nn": float(s1["y_nn"][int(i)]),
                "y_ridge": float(s1["y_ridge"][int(i)]), "y_xn": float(yxn_all[i]),
                "d_mu": float(sd_samps[j].mean()), "d_sd": float(sd_samps[j].std()),
                "d_p_pos": float((sd_samps[j] > 0).mean()),
                "r_mu": float(sr_samps[j].mean()), "r_sd": float(sr_samps[j].std()),
                "r_p_pos": float((sr_samps[j] > 0).mean()),
                "d_p10": float(np.percentile(sd_samps[j], 10)), "d_p90": float(np.percentile(sd_samps[j], 90)),
                "d_p25": float(np.percentile(sd_samps[j], 25)), "d_p75": float(np.percentile(sd_samps[j], 75)),
                "r_p10": float(np.percentile(sr_samps[j], 10)), "r_p90": float(np.percentile(sr_samps[j], 90)),
                "r_p25": float(np.percentile(sr_samps[j], 25)), "r_p75": float(np.percentile(sr_samps[j], 75)),
            })
        print(f"  [{qi+1:2d}/12] {q} done ({time.time()-t0:.1f}s)", flush=True)

    Sd = np.concatenate(Sd_list, axis=0)
    Sr = np.concatenate(Sr_list, axis=0)
    yt = np.array(yt_l); yc = np.array(yc_l); yx = np.array(yx_l); yn = np.array(yn_l); yr = np.array(yr_l); yxn = np.array(yxn_l)
    d_mu = np.array([r["d_mu"] for r in out_rows]); d_sd = np.array([r["d_sd"] for r in out_rows])
    r_mu = np.array([r["r_mu"] for r in out_rows]); r_sd = np.array([r["r_sd"] for r in out_rows])
    m26 = np.array([d.year == 2026 for d in dt_l])

    def fm(p):
        r2 = 1.0 - float(np.sum((yt - p) ** 2)) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
        ic = float(np.corrcoef(yt, p)[0, 1])
        mae = float(np.mean(np.abs(yt - p)))
        dr = float(np.mean(np.sign(yt) == np.sign(p)) * 100.0)
        ry, rp = yt - yc, p - yc
        rr2 = 1.0 - float(np.sum((ry - rp) ** 2)) / (float(np.sum((ry - ry.mean()) ** 2)) + 1e-9)
        rr2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
        return f"R²={r2:+.3f} IC={ic:+.3f} MAE={mae:5.1f} Dir={dr:4.1f}% rR²={rr2:+.3f} 26rR²={rr2_26:+.3f}"

    print("\n=== 1. FORECAST SKILL (12 untouched 3m blocks, + Lean4 Prevruns 53f, n=1,084) ===")
    for lbl, p in [
        ("XGBoost alone", yx),
        ("JAX MLP (NN) alone", yn),
        ("JAX Ridge alone", yr),
        ("Stage1: XGB+NN (50/50)", yxn),
        ("Stage1+: XGB+NN+Ridge", (yx + yn + yr) / 3.0),
        ("Stage2A: Direct LowDim CFM(y|z)", d_mu),
        ("Stage2B: Resid  LowDim CFM(r|z)", r_mu),
    ]:
        print(f"  {lbl:32s} | {fm(p)}")

    print("\n=== 2. CALIBRATION ===")
    for lbl, S, mu, sd, k in [("Direct LowDim CFM", Sd, d_mu, d_sd, "d"), ("Resid  LowDim CFM", Sr, r_mu, r_sd, "r")]:
        p10 = np.array([r[f"{k}_p10"] for r in out_rows]); p90 = np.array([r[f"{k}_p90"] for r in out_rows])
        p25 = np.array([r[f"{k}_p25"] for r in out_rows]); p75 = np.array([r[f"{k}_p75"] for r in out_rows])
        c80 = float(np.mean((yt >= p10) & (yt <= p90)) * 100.0)
        c50 = float(np.mean((yt >= p25) & (yt <= p75)) * 100.0)
        crps = sfm.crps_from_samples(S, yt)
        rho, pv = stats.spearmanr(sd, np.abs(yt - mu))
        rho_b, pvb = stats.spearmanr(sd, np.abs(yt - yxn))
        print(f"  {lbl:18s} | CRPS=₹{crps:5.1f} | 80%={c80:4.1f}% | 50%={c50:4.1f}% | rho(σ,|err|)={rho:+.3f} (p={pv:.2e}) | vs y_xn={rho_b:+.3f} (p={pvb:.2e})")

    print("\n=== 3. MCX ELECDMBL 10:00 IST REAL BID/ASK (1 Lot = 50 MWh, 10k JAX Sign-Perm) ===")
    pdf = pl.DataFrame(out_rows).with_columns(
        (pl.col("d_mu") / (pl.col("d_sd") + 1e-6)).alias("zd"),
        (pl.col("r_mu") / (pl.col("r_sd") + 1e-6)).alias("zr"),
        (pl.col("y_xn") / (pl.col("r_sd") + 1e-6)).alias("zxn_r"),
        (pl.col("y_xn") / (pl.col("d_sd") + 1e-6)).alias("zxn_d"),
        pl.max_horizontal(pl.col("d_p_pos"), 1.0 - pl.col("d_p_pos")).alias("pd"),
        pl.max_horizontal(pl.col("r_p_pos"), 1.0 - pl.col("r_p_pos")).alias("pr"),
    )
    mj = sfm.load_mcx_1000_panel().join(pdf, on="date", how="inner").sort("date")
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)
    rules = [
        ("XGB+NN |ŷ|≥350 → P1", lambda r: sgn(r["y_xn"]) if abs(r["y_xn"]) >= 350 else 0, "p1_close"),
        ("Direct-CFM(y|z) |μ|≥350 → P1", lambda r: sgn(r["d_mu"]) if abs(r["d_mu"]) >= 350 else 0, "p1_close"),
        ("Direct-CFM(y|z) |μ/σ|≥0.8 → P1", lambda r: sgn(r["d_mu"]) if abs(r["zd"]) >= 0.8 and abs(r["d_mu"]) >= 250 else 0, "p1_close"),
        ("Direct-CFM(y|z) |μ/σ|≥1.0 → P1", lambda r: sgn(r["d_mu"]) if abs(r["zd"]) >= 1.0 else 0, "p1_close"),
        ("Direct-CFM(y|z) P≥0.75 → P1", lambda r: sgn(r["d_mu"]) if r["pd"] >= 0.75 and abs(r["d_mu"]) >= 250 else 0, "p1_close"),
        ("Resid-CFM(r|z)  |μ|≥350 → P1", lambda r: sgn(r["r_mu"]) if abs(r["r_mu"]) >= 350 else 0, "p1_close"),
        ("Resid-CFM(r|z)  |μ/σ|≥0.8 → P1", lambda r: sgn(r["r_mu"]) if abs(r["zr"]) >= 0.8 and abs(r["r_mu"]) >= 250 else 0, "p1_close"),
        ("Resid-CFM(r|z)  |μ/σ|≥1.0 → P1", lambda r: sgn(r["r_mu"]) if abs(r["zr"]) >= 1.0 else 0, "p1_close"),
        ("Resid-CFM(r|z)  P≥0.75 → P1", lambda r: sgn(r["r_mu"]) if r["pr"] >= 0.75 and abs(r["r_mu"]) >= 250 else 0, "p1_close"),
        ("XGB+NN+d_σ |ŷ/σ|≥0.8 → P1", lambda r: sgn(r["y_xn"]) if abs(r["zxn_d"]) >= 0.8 and abs(r["y_xn"]) >= 250 else 0, "p1_close"),
        ("Direct-CFM(y|z) |μ/σ|≥0.8 → P2", lambda r: sgn(r["d_mu"]) if abs(r["zd"]) >= 0.8 and abs(r["d_mu"]) >= 250 else 0, "p2_close"),
        ("Resid-CFM(r|z)  |μ/σ|≥0.8 → P2", lambda r: sgn(r["r_mu"]) if abs(r["zr"]) >= 0.8 and abs(r["r_mu"]) >= 250 else 0, "p2_close"),
    ]
    md = [
        "# Two-Stage Pipeline: `XGB + JAX MLP (NN)` → Low-Dim `CFM` on Outputs Only",
        "",
        "| Rule | n | Net ₹ | WR% | PF | t-stat | MaxDD ₹ | Pos Q | L6M ₹ | L3M ₹ | `p_sign` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, fn, ex in rules:
        r = src.eval_mcx_with_perm(mj, fn, ex)
        line = f"| **{lbl}** | {r['n']} | **{fmt_rs(r['net'])}** | {r['wr']:.1f}% | {r['pf']:.2f} | {r['t']:+.2f} | {fmt_rs(r['dd'])} | {r['pos_q']}/6 | {fmt_rs(r['l6m'])} | {fmt_rs(r['l3m'])} | {r['p_sign']:.4f} |"
        print(" ", line)
        md.append(line)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_MD} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
