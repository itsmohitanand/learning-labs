"""One model with a K-dimensional output (default K=3, --k 7): (y1 .. yK), y_k = VWAP(t+1..t+k) - DAM_t.

Same machinery and settings as MorningPulse, made multi-output:
  Stage 1  XGBoost multi-output trees + 10-seed MLP with 3 output units, on Raw and per-column Rank-Gauss targets.
  Stage 2  Residual CFM whose velocity field moves a 3-vector, so it samples JOINT paths (y1, y2, y3);
           Student-t base noise shares its chi-square draw across the 3 dims. Raw + Rank-Gauss 50/50 mixture.
Inputs: MorningPulse's 53 features + week window features for k = 1, 2, 3 (wide, suffix _k1.._k3).
Quarterly walk-forward; a training row dated s is used only if s + 3 < fold start (all 3 targets realised).
Prod code untouched: the 3-output MLP/CFM live here, reusing prod's layers, AdamW and padding helpers.

  uv run python -m analysis.scripts.week_ahead_cfm3
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import time

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

from analysis.scripts.week_ahead_dam import WIN, build as build_week
from prod.quant.features import FEATURE_COLS_53, build_feature_table
from prod.quant.models import DeltaDAMConfig, ew_weights
from prod.quant.predictors import JaxEWRidgeModel, JaxMLPRegressor, RankGaussTransform, RegularizedXGBModel
from prod.quant.predictors.cfm import _time_embed
from prod.quant.predictors.mlp import _forward as mlp_forward, _pad_to_bucket, adamw_init, adamw_step, layer_norm
from prod.quant.validation import score_distribution
from prod.quant.walkforward import iter_folds
from prod.tech.config import DATA_DIR, IEX_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather

K = 3
FREQ = "quarterly"
D1H: list[int] | None = None  # --day1-head: input columns of the dedicated single-output day-1 Stage 1 (53 + k1 window)
W1 = 1.0  # loss weight of horizon k=1 relative to the others (dims renormalised to mean 1); 1.0 = plain model


def dim_w(D: int) -> np.ndarray:
    w = np.ones(D)
    w[0] = W1
    return (w / w.mean()).astype(np.float32)
OUT = DATA_DIR / "datasets" / "week_ahead_cfm3_oof.parquet"  # K=7 -> week_ahead_cfm7_oof.parquet


# ---------------------------------------------------------------- shared training loop (prod schedule)
def _gl(k, m, n, s=1.0):
    return jax.random.normal(k, (m, n), dtype=jnp.float32) * (s / jnp.sqrt(float(m)))


def _init_net(key, in_dim, hid, out):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"W1": _gl(k1, in_dim, hid), "b1": jnp.zeros(hid, jnp.float32),
            "W2": _gl(k2, hid, hid), "b2": jnp.zeros(hid, jnp.float32),
            "Wo": _gl(k3, hid, out, 0.1), "bo": jnp.zeros(out, jnp.float32)}


def _make_trainer(init_fn, loss_fn, val_fn, n_steps, bs, lr, wd, check_every):
    vg = jax.value_and_grad(loss_fn)

    def one_seed(key, Xf, yf, wf, cut, Xv, yv, vmask):
        ki, kt, kv = jax.random.split(key, 3)
        p0 = init_fn(ki)
        m0, v0 = adamw_init(p0)

        def body(c, s):
            p, m, v, kc, bvl, bst, bp = c
            kc, sk = jax.random.split(kc)
            lr_s = jnp.float32(lr) * (0.1 + 0.9 * 0.5 * (1.0 + jnp.cos(jnp.pi * jnp.float32(s) / jnp.float32(n_steps))))
            bi = jax.random.randint(sk, (bs,), 0, cut)
            _, g = vg(p, yf[bi], Xf[bi], wf[bi], sk)
            p, m, v = adamw_step(p, g, m, v, s, lr_s, wd)

            def chk(a):
                pp, b1, b2, b3 = a
                vl = val_fn(pp, yv, Xv, kv, vmask)
                return jax.lax.cond(vl < b1, lambda: (vl, s, pp), lambda: (b1, b2, b3))

            bvl, bst, bp = jax.lax.cond((s % check_every == 0) | (s == n_steps), chk, lambda a: (a[1], a[2], a[3]), (p, bvl, bst, bp))
            return (p, m, v, kc, bvl, bst, bp), None

        (_, _, _, _, _, _, bp), _ = jax.lax.scan(body, (p0, m0, v0, kt, jnp.float32(1e9), jnp.int32(n_steps), p0),
                                                 jnp.arange(1, n_steps + 1, dtype=jnp.int32))
        return bp

    return jax.jit(jax.vmap(one_seed, in_axes=(0, None, None, None, None, None, None, None)))


class _Std:
    def fit(self, A, w):
        ws = w / w.sum()
        self.mu = (ws[:, None] * A).sum(0)
        self.sd = np.sqrt((ws[:, None] * (A - self.mu) ** 2).sum(0)) + 1e-6
        return self

    def fwd(self, A, clip):
        return np.clip((A - self.mu) / self.sd, -clip, clip).astype(np.float32)


def _split(Xs, ys, w, val_frac=0.15):
    cut = max(1, int(len(ys) * (1 - val_frac)))
    n_val = max(1, len(ys) - cut)
    Xv = _pad_to_bucket(Xs[cut:], 128)
    return (jnp.asarray(_pad_to_bucket(Xs[:cut], 512)), jnp.asarray(_pad_to_bucket(ys[:cut], 512)),
            jnp.asarray(_pad_to_bucket(w[:cut].astype(np.float32), 512)), jnp.int32(cut),
            jnp.asarray(Xv), jnp.asarray(_pad_to_bucket(ys[cut:], 128)),
            jnp.asarray((np.arange(Xv.shape[0]) < n_val).astype(np.float32)[:, None]), min(256, cut))


# ---------------------------------------------------------------- multi-output MLP (prod JaxMLPRegressor, D outputs)
class MultiMLP:
    def __init__(self, n_ens=10, hid=48, n_steps=500, lr=3e-3, wd=1e-2, x_noise=0.08, seed=31):
        self.__dict__.update(n_ens=n_ens, hid=hid, n_steps=n_steps, lr=lr, wd=wd, x_noise=x_noise, seed=seed)

    def fit(self, X, Y, w):
        self.sx, self.sy = _Std().fit(X, w), _Std().fit(Y, w)
        Xf, yf, wf, cut, Xv, yv, vm, bs = _split(self.sx.fwd(X, 4), self.sy.fwd(Y, 5), w)
        d_in, d_out, xn = X.shape[1], Y.shape[1], self.x_noise
        dw = jnp.asarray(dim_w(d_out))

        def loss(p, y, x, ww, key):
            pred = mlp_forward(p, x + xn * jax.random.normal(key, x.shape, dtype=jnp.float32))
            return jnp.sum(ww * jnp.sum(dw * (pred - y) ** 2, -1)) / (jnp.sum(ww) + 1e-8)

        def val(p, y, x, _k, m):
            return jnp.sum(m * dw * (mlp_forward(p, x) - y) ** 2) / jnp.maximum(jnp.sum(m) * d_out, 1.0)

        tr = _make_trainer(lambda k: _init_net(k, d_in, self.hid, d_out), loss, val, self.n_steps, bs, self.lr, self.wd, 50)
        keys = jnp.stack([jax.random.PRNGKey(self.seed * 100 + e * 17) for e in range(self.n_ens)])
        self.P = tr(keys, Xf, yf, wf, cut, Xv, yv, vm)
        return self

    def predict(self, X):
        Xs = jnp.asarray(self.sx.fwd(X, 4))
        out = jax.vmap(lambda p: mlp_forward(p, Xs))(self.P)  # (E, n, D)
        return np.asarray(out, dtype=np.float64).mean(0) * self.sy.sd + self.sy.mu


# ---------------------------------------------------------------- multi-output residual CFM (joint D-dim flow)
def _vel(p, r, tau, x):
    inp = jnp.concatenate([r, _time_embed(tau), jnp.clip(x, -4.0, 4.0)], axis=-1)
    h1 = jax.nn.silu(layer_norm(inp @ p["W1"] + p["b1"]))
    h2 = h1 + jax.nn.silu(layer_norm(h1 @ p["W2"] + p["b2"]))
    return jnp.clip(h2 @ p["Wo"] + p["bo"], -10.0, 10.0)


@jax.jit
def _heun(p, x, eps):
    n = 16
    dtau = jnp.float32(1.0 / n)
    xb = jnp.broadcast_to(x[:, None, :], (x.shape[0], eps.shape[1], x.shape[1]))

    def body(i, y):
        t0 = jnp.full(y.shape[:2] + (1,), i * dtau, dtype=jnp.float32)
        v0 = _vel(p, y, t0, xb)
        ye = jnp.clip(y + dtau * v0, -6.0, 6.0)
        v1 = _vel(p, ye, t0 + dtau, xb)
        return jnp.clip(y + 0.5 * dtau * (v0 + v1), -6.0, 6.0)

    return jax.lax.fori_loop(0, n, body, eps)


class MultiCFM:
    def __init__(self, n_ens=10, hid=32, n_steps=800, n_samples=128, lr=3e-3, wd=3e-3, x_noise=0.03, heavy_df=5.0, seed=501):
        self.__dict__.update(n_ens=n_ens, hid=hid, n_steps=n_steps, n_samples=n_samples, lr=lr, wd=wd,
                             x_noise=x_noise, heavy_df=heavy_df, seed=seed)

    def fit(self, Z, R, w):
        self.sx, self.sy = _Std().fit(Z, w), _Std().fit(R, w)
        Xf, yf, wf, cut, Xv, yv, vm, bs = _split(self.sx.fwd(Z, 4), self.sy.fwd(R, 5), w)
        D, xn = R.shape[1], self.x_noise
        dw = jnp.asarray(dim_w(D))
        self.D = D

        def flow_sq(p, y1, x, key):
            k1, k2 = jax.random.split(key)
            y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
            tau = jax.random.uniform(k2, y1.shape[:-1] + (1,), dtype=jnp.float32)
            return jnp.sum(dw * (_vel(p, (1 - tau) * y0 + tau * y1, tau, x) - (y1 - y0)) ** 2, -1)

        def loss(p, y1, x, ww, key):
            ka, kb = jax.random.split(key)
            sq = flow_sq(p, y1, x + xn * jax.random.normal(kb, x.shape, dtype=jnp.float32), ka)
            return jnp.sum(ww * sq) / (jnp.sum(ww) + 1e-8)

        def val(p, y1, x, key, m):
            return jnp.sum(m[:, 0] * flow_sq(p, y1, x, key)) / jnp.maximum(jnp.sum(m), 1.0)

        in_dim = D + 8 + Z.shape[1]
        tr = _make_trainer(lambda k: _init_net(k, in_dim, self.hid, D), loss, val, self.n_steps, bs, self.lr, self.wd, 75)
        keys = jnp.stack([jax.random.PRNGKey(self.seed * 100 + e * 17) for e in range(self.n_ens)])
        P = tr(keys, Xf, yf, wf, cut, Xv, yv, vm)
        self.P = [{k: v[e] for k, v in P.items()} for e in range(self.n_ens)]
        return self

    def sample(self, Z):
        X = jnp.asarray(self.sx.fwd(Z, 4))
        n, S, D, df = Z.shape[0], self.n_samples, self.D, self.heavy_df
        out = []
        for e, p in enumerate(self.P):
            kn, kc = jax.random.split(jax.random.PRNGKey(self.seed * 100 + e * 17 + 3))
            g = jax.random.normal(kn, (n, S, D), dtype=jnp.float32)
            chi = jax.random.gamma(kc, df / 2.0, shape=(n, S, 1), dtype=jnp.float32) * 2.0  # shared across horizons
            eps = jnp.clip(g / jnp.sqrt(chi / df + 1e-6) * jnp.sqrt((df - 2.0) / df), -5.0, 5.0)
            out.append(np.asarray(_heun(p, X, eps), dtype=np.float64) * self.sy.sd + self.sy.mu)
        return np.concatenate(out, axis=1)  # (n, E*S, D)


class multi_xgb:
    """Multi-output-tree XGB. Targets are standardised and scaled by sqrt(dim weight), so the summed squared-error
    split gain weights horizons like the MLP/CFM losses (with W1=1 this only standardises the columns)."""

    def fit(self, X, Y, w):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-9
        self.c = np.sqrt(dim_w(Y.shape[1])).astype(np.float64)
        self.m = RegularizedXGBModel()
        self.m.params.update(tree_method="hist", multi_strategy="multi_output_tree")
        self.m.fit(X, (Y - self.mu) / self.sd * self.c, w)
        return self

    def predict(self, X):
        return self.m.predict(X).reshape(len(X), -1) / self.c * self.sd + self.mu


class ColRG:
    def fit(self, Y):
        self.t = [RankGaussTransform().fit(Y[:, j]) for j in range(Y.shape[1])]
        return self

    def forward(self, Y):
        return np.column_stack([t.forward(Y[:, j]) for j, t in enumerate(self.t)])

    def inverse(self, S):  # (n, m, D)
        return np.stack([t.inverse(S[..., j]) for j, t in enumerate(self.t)], axis=-1)


# ---------------------------------------------------------------- data
def load(live: dt.date | None = None) -> tuple[pl.DataFrame, list[str], list[str]]:
    iex = load_iex_bundle(IEX_DIR)
    feats, _, cal_cols = build_feature_table(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False)
    week = build_week()
    win = [c for c in WIN if c != "k"]
    df = feats.drop("target_delta_dam", strict=False)
    wcols = []
    for k in range(1, K + 1):
        wk = week.filter(pl.col("k") == float(k)).select("date", pl.col("y").alias(f"y{k}"),
                                                          *[pl.col(c).alias(f"{c}_k{k}") for c in win])
        df = df.join(wk, on="date", how="inner")
        wcols += [f"{c}_k{k}" for c in win]
    labelled = pl.all_horizontal([pl.col(f"y{k}").is_not_null() for k in range(1, K + 1)])
    df = (df.filter(labelled | (pl.col("date") == live) if live else labelled)
          .with_columns([pl.col(c).fill_null(0.0).fill_nan(0.0) for c in wcols]).sort("date"))
    return df, FEATURE_COLS_53 + wcols, cal_cols


def folds(dates, start):
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    out = []
    for f, tr, te in iter_folds(dates, FREQ, start_date=start):
        tr = tr & (d_ord + K < f.start.toordinal())
        out.append((f, tr, te))
    return out, d_ord


def day1_head(Xtr, y1, g1, w, Xte, cfg, seed):
    """MorningPulse's own Stage 1 for horizon 1 (single-output XGB + 10 MLPs, Raw and Rank-Gauss) on its own inputs."""
    A, B = Xtr[:, D1H], Xte[:, D1H]
    mlp = lambda: JaxMLPRegressor(n_ens=cfg.mlp_n_ens, hid=cfg.mlp_hid, n_steps=cfg.mlp_steps, refit_full=False, seed=seed)
    return (RegularizedXGBModel().fit(A, y1, w).predict(B), mlp().fit(A, y1, w).predict(B),
            RegularizedXGBModel().fit(A, g1, w).predict(B), mlp().fit(A, g1, w).predict(B))


def score_live(live, df, X, Y, lab, vol, cap, idx, Zr, Zg, br, bg, d_ord, cfg, fi, t0) -> int:
    """Production-style fit: Stage 1 on all labelled days, Stage 2 on all Stage-1 OOF days; sample the live day."""
    i = df["date"].to_list().index(live)
    tr = lab & (d_ord + K <= live.toordinal())
    w = ew_weights(d_ord[tr], cfg.ew_half_life_days)
    x = X[i : i + 1]
    rx = multi_xgb().fit(X[tr], Y[tr], w).predict(x).reshape(-1, K)
    rn = MultiMLP(cfg.mlp_n_ens, cfg.mlp_hid, cfg.mlp_steps, seed=cfg.stage1_seed + fi).fit(X[tr], Y[tr], w).predict(x)
    rgt = ColRG().fit(Y[tr])
    G = rgt.forward(Y[tr])
    gx = multi_xgb().fit(X[tr], G, w).predict(x).reshape(-1, K)
    gn = MultiMLP(cfg.mlp_n_ens, cfg.mlp_hid, cfg.mlp_steps, seed=cfg.stage1_seed + fi).fit(X[tr], G, w).predict(x)
    if D1H:
        rx[:, 0], rn[:, 0], gx[:, 0], gn[:, 0] = day1_head(X[tr], Y[tr, 0], G[:, 0], w, x, cfg, cfg.stage1_seed + fi)
    print(f"  live Stage-1 fit on {tr.sum()} days [{time.time() - t0:.0f}s]", flush=True)
    z = lambda a, b: np.column_stack([a, b, np.abs(a - b), vol[i : i + 1], cap[i : i + 1]])
    w2 = ew_weights(d_ord[idx], cfg.ew_half_life_days)
    kw = dict(heavy_df=cfg.cfm_heavy_df, seed=cfg.stage2_seed + fi)
    cr = MultiCFM(cfg.cfm_n_ens, cfg.cfm_hid, cfg.cfm_steps, cfg.cfm_samples_per_seed, **kw).fit(Zr[idx], Y[idx] - br[idx], w2)
    Sr = (0.5 * (rx + rn))[:, None, :] + cr.sample(z(rx, rn))
    rg2 = ColRG().fit(Y[idx])
    cg = MultiCFM(cfg.cfm_n_ens, cfg.cfm_hid, cfg.cfm_steps, cfg.cfm_samples_per_seed, **kw).fit(Zg[idx], rg2.forward(Y[idx]) - bg[idx], w2)
    Sg = rg2.inverse((0.5 * (gx + gn))[:, None, :] + cg.sample(z(gx, gn)))
    S = np.concatenate([Sr, Sg], axis=1)[0]  # (samples, K)
    print(f"  live Stage-2 fit on {len(idx)} days [{time.time() - t0:.0f}s]", flush=True)
    out = DATA_DIR / "datasets" / f"week_ahead_cfm{K}_live_{live}.npy"
    np.save(out, S.astype(np.float32))
    pp = (S > 0).mean(0)
    q = np.quantile(S, [0.1, 0.5, 0.9], axis=0)
    print(f"\n=== {K}-output week model, live {live}: y_k = VWAP(next k days) - DAM_t ===")
    with pl.Config(tbl_rows=10, tbl_width_chars=200):
        print(pl.DataFrame({"k": np.arange(1, K + 1), "mu": S.mean(0).round(0), "sd": S.std(0).round(0), "p_up": pp.round(3),
                            "p10": q[0].round(0), "p50": q[1].round(0), "p90": q[2].round(0)}))
    print(f"P(all {K} cumulative averages below DAM_t) = {(S < 0).all(1).mean():.3f} | above = {(S > 0).all(1).mean():.3f}")
    print(f"saved samples {out}")
    return 0


def main() -> int:
    global K, OUT, FREQ, W1, D1H
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3, help="number of horizons (outputs)")
    ap.add_argument("--live", type=dt.date.fromisoformat, default=None, help="score this date with models fit on all known data")
    ap.add_argument("--day1-head", action="store_true", help="dedicated MorningPulse-style Stage 1 for k=1")
    ap.add_argument("--w1", type=float, default=1.0, help="loss weight of k=1 vs other horizons (1 = plain)")
    ap.add_argument("--freq", default="quarterly", choices=["monthly", "quarterly"], help="walk-forward refit frequency")
    ap.add_argument("--mlp-hid", type=int, default=None, help="override MLP hidden width (prod 48)")
    ap.add_argument("--cfm-hid", type=int, default=None, help="override CFM hidden width (prod 32)")
    args = ap.parse_args()
    K, live, FREQ, W1 = args.k, args.live, args.freq, args.w1
    cfg = DeltaDAMConfig()
    if args.mlp_hid or args.cfm_hid:
        cfg = dataclasses.replace(cfg, mlp_hid=args.mlp_hid or cfg.mlp_hid, cfm_hid=args.cfm_hid or cfg.cfm_hid)
    tag = ("" if FREQ == "quarterly" else f"_{FREQ}") + (f"_h{cfg.mlp_hid}-{cfg.cfm_hid}" if args.mlp_hid or args.cfm_hid else "") + (f"_w1-{W1:g}" if W1 != 1.0 else "") + ("_d1head" if args.day1_head else "")
    OUT = DATA_DIR / "datasets" / f"week_ahead_cfm{K}{tag}_oof.parquet"
    print(f"K={K} freq={FREQ} w1={W1} mlp_hid={cfg.mlp_hid} cfm_hid={cfg.cfm_hid} -> {OUT.name}", flush=True)
    t0 = time.time()
    df, cols, cal_cols = load(live)
    D1H = [cols.index(c) for c in cols if c in FEATURE_COLS_53 or c.endswith("_k1")] if args.day1_head else None
    X = df.select(cols).to_numpy().astype(np.float64)
    Xc = df.select(cal_cols).to_numpy().astype(np.float64)
    Y = df.select([f"y{k}" for k in range(1, K + 1)]).to_numpy().astype(np.float64)
    vol = df["vol14_ddam"].to_numpy().astype(np.float64)
    cap = df["d15_cap_frac"].to_numpy().astype(np.float64)
    dates = df["date"].to_list()
    lab = ~np.isnan(Y).any(axis=1)
    print(f"{df.height} days ({lab.sum()} labelled), {len(cols)} inputs, targets y1..y{K}", flush=True)

    # Stage 1 OOF
    n = len(dates)
    oof = {k: np.full((n, K), np.nan) for k in ("rx", "rn", "gx", "gn", "cal")}
    fl, d_ord = folds(dates, dt.date(2023, 1, 1))
    for fi, (f, tr, te) in enumerate(fl):
        tr = tr & lab
        w = ew_weights(d_ord[tr], cfg.ew_half_life_days)
        Ytr = Y[tr]
        oof["cal"][te] = np.column_stack([JaxEWRidgeModel(l2_alpha=30.0).fit(Xc[tr], Ytr[:, j], w).predict(Xc[te]) for j in range(K)])
        oof["rx"][te] = multi_xgb().fit(X[tr], Ytr, w).predict(X[te]).reshape(-1, K)
        oof["rn"][te] = MultiMLP(cfg.mlp_n_ens, cfg.mlp_hid, cfg.mlp_steps, seed=cfg.stage1_seed + fi).fit(X[tr], Ytr, w).predict(X[te])
        G = ColRG().fit(Ytr).forward(Ytr)
        oof["gx"][te] = multi_xgb().fit(X[tr], G, w).predict(X[te]).reshape(-1, K)
        oof["gn"][te] = MultiMLP(cfg.mlp_n_ens, cfg.mlp_hid, cfg.mlp_steps, seed=cfg.stage1_seed + fi).fit(X[tr], G, w).predict(X[te])
        if D1H:
            h = day1_head(X[tr], Ytr[:, 0], G[:, 0], w, X[te], cfg, cfg.stage1_seed + fi)
            for key, v in zip(("rx", "rn", "gx", "gn"), h):
                oof[key][te, 0] = v
        print(f"  S1 {f.label} train {tr.sum()} test {te.sum()} [{time.time() - t0:.0f}s]", flush=True)

    # Stage 2 OOF (on Stage-1 OOF rows only)
    ok = ~np.isnan(oof["rx"][:, 0]) & lab
    idx = np.nonzero(ok)[0]
    ctx = lambda a, b: np.column_stack([a, b, np.abs(a - b), vol, cap])
    Zr, Zg = ctx(oof["rx"], oof["rn"]), ctx(oof["gx"], oof["gn"])
    br, bg = 0.5 * (oof["rx"] + oof["rn"]), 0.5 * (oof["gx"] + oof["gn"])
    if live:
        return score_live(live, df, X, Y, lab, vol, cap, idx, Zr, Zg, br, bg, d_ord, cfg, len(fl), t0)
    sub_dates = [dates[i] for i in idx]
    fl2, d2 = folds(sub_dates, dt.date(2024, 1, 1))
    S_l, te_idx = [], []
    for fi, (f, tr, te) in enumerate(fl2):
        tri, tei = idx[tr], idx[te]
        w = ew_weights(d2[tr], cfg.ew_half_life_days)
        cr = MultiCFM(cfg.cfm_n_ens, cfg.cfm_hid, cfg.cfm_steps, cfg.cfm_samples_per_seed, heavy_df=cfg.cfm_heavy_df,
                      seed=cfg.stage2_seed + fi).fit(Zr[tri], Y[tri] - br[tri], w)
        Sr = br[tei][:, None, :] + cr.sample(Zr[tei])
        rg = ColRG().fit(Y[tri])
        cg = MultiCFM(cfg.cfm_n_ens, cfg.cfm_hid, cfg.cfm_steps, cfg.cfm_samples_per_seed, heavy_df=cfg.cfm_heavy_df,
                      seed=cfg.stage2_seed + fi).fit(Zg[tri], rg.forward(Y[tri]) - bg[tri], w)
        Sg = rg.inverse(bg[tei][:, None, :] + cg.sample(Zg[tei]))
        S_l.append(np.concatenate([Sr, Sg], axis=1))
        te_idx.extend(tei.tolist())
        print(f"  S2 {f.label} train {len(tri)} test {len(tei)} [{time.time() - t0:.0f}s]", flush=True)

    S = np.concatenate(S_l, axis=0)  # (n_oof, samples, K)
    te_idx = np.array(te_idx)
    d_oof = [dates[i] for i in te_idx]
    rows, frames = [], []
    for j in range(K):
        Sj, yj = S[:, :, j], Y[te_idx, j]
        summ, _ = score_distribution(f"k={j + 1}", Sj, yj, oof["cal"][te_idx, j], d_oof)
        rows.append({"k": j + 1, **{m: summ[m] for m in ("n", "r2", "dir", "mae", "crps", "c50", "c80", "ks_p")}})
        pp = (Sj > 0).mean(1)
        q = np.quantile(Sj, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1)
        frames.append(pl.DataFrame({"date": d_oof, "k": j + 1, "y_true": yj, "mu": Sj.mean(1), "sd": Sj.std(1), "p_pos": pp,
                                    "p_win": np.maximum(pp, 1 - pp), "p10": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p90": q[4]}))
    out = pl.concat(frames).sort("date", "k")
    out.write_parquet(OUT)
    np.save(OUT.with_suffix(".samples.npy"), S.astype(np.float32)[:, ::8, :])  # thinned joint samples for path checks

    # joint-path checks: model's sample correlation vs realised; sign agreement across k
    C = np.mean([np.corrcoef(S[i, :, :].T) for i in range(0, len(S), 5)], axis=0)
    R = np.corrcoef((Y[te_idx] - S.mean(1)).T)
    pairs = [(0, 1), (0, K - 1), (K - 2, K - 1)]
    print("\ncorr pairs", [f"y{a + 1}-y{b + 1}" for a, b in pairs], "model samples", np.round([C[a, b] for a, b in pairs], 3),
          "| realised errors", np.round([R[a, b] for a, b in pairs], 3))
    print(f"\n=== {K}-output week model (XGB + MLP -> joint CFM), {FREQ}, OOF 2024-01 -> ===")
    with pl.Config(tbl_rows=10, tbl_width_chars=200, tbl_cols=12):
        print(pl.DataFrame(rows))
    print(f"saved {OUT} [{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
