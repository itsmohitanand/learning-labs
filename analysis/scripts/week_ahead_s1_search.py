"""Stage-1 architecture / hyperparameter search for the 7-output week model (raw branch, point forecasts).

MLP variants: dropout, depth (residual LayerNorm+SiLU blocks), width, weight decay, input noise.
XGB variants: depth, learning rate, column sampling. Each variant replaces one component; the blend partner is the
baseline of the other component (blend = 0.5 XGB + 0.5 MLP, as in MorningPulse).
Quarterly walk-forward from 2023 with the 7-day leak guard. SELECT on 2024-2025 only; 2026 is reported for the
chosen configs as an untouched confirmation.

  uv run python -m analysis.scripts.week_ahead_s1_search
"""

from __future__ import annotations

import datetime as dt
import time

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

import analysis.scripts.week_ahead_cfm3 as W
from prod.quant.models import DeltaDAMConfig, ew_weights
from prod.quant.predictors import RegularizedXGBModel
from prod.quant.predictors.mlp import layer_norm
from prod.tech.config import DATA_DIR

OUT = DATA_DIR / "datasets" / "week_ahead_s1_search.parquet"


class DeepMLP(W.MultiMLP):
    """Multi-output residual MLP: input layer + (n_layers-1) residual blocks, LayerNorm+SiLU, optional dropout."""

    def __init__(self, n_layers=2, dropout=0.0, **kw):
        super().__init__(**kw)
        self.n_layers, self.dropout = n_layers, dropout

    def _init(self, key, d_in, d_out):
        ks = jax.random.split(key, self.n_layers + 1)
        g = lambda k, m, n, s=1.0: jax.random.normal(k, (m, n), dtype=jnp.float32) * (s / jnp.sqrt(float(m)))
        p = {"W1": g(ks[0], d_in, self.hid), "b1": jnp.zeros(self.hid, jnp.float32)}
        for i in range(2, self.n_layers + 1):
            p[f"W{i}"], p[f"b{i}"] = g(ks[i - 1], self.hid, self.hid), jnp.zeros(self.hid, jnp.float32)
        p["Wo"], p["bo"] = g(ks[-1], self.hid, d_out, 0.1), jnp.zeros(d_out, jnp.float32)
        return p

    def _fwd(self, p, x, key=None):
        h = jax.nn.silu(layer_norm(jnp.clip(x, -4.0, 4.0) @ p["W1"] + p["b1"]))
        for i in range(2, self.n_layers + 1):
            z = jax.nn.silu(layer_norm(h @ p[f"W{i}"] + p[f"b{i}"]))
            if key is not None and self.dropout > 0:
                key, sk = jax.random.split(key)
                z = z * jax.random.bernoulli(sk, 1.0 - self.dropout, z.shape) / (1.0 - self.dropout)
            h = h + z
        return jnp.clip(h @ p["Wo"] + p["bo"], -6.0, 6.0)

    def fit(self, X, Y, w):
        self.sx, self.sy = W._Std().fit(X, w), W._Std().fit(Y, w)
        Xf, yf, wf, cut, Xv, yv, vm, bs = W._split(self.sx.fwd(X, 4), self.sy.fwd(Y, 5), w)
        d_in, d_out, xn = X.shape[1], Y.shape[1], self.x_noise

        def loss(p, y, x, ww, key):
            k1, k2 = jax.random.split(key)
            pred = self._fwd(p, x + xn * jax.random.normal(k1, x.shape, dtype=jnp.float32), k2)
            return jnp.sum(ww * jnp.sum((pred - y) ** 2, -1)) / (jnp.sum(ww) + 1e-8)

        def val(p, y, x, _k, m):
            return jnp.sum(m * (self._fwd(p, x) - y) ** 2) / jnp.maximum(jnp.sum(m) * d_out, 1.0)

        tr = W._make_trainer(lambda k: self._init(k, d_in, d_out), loss, val, self.n_steps, bs, self.lr, self.wd, 50)
        keys = jnp.stack([jax.random.PRNGKey(self.seed * 100 + e * 17) for e in range(self.n_ens)])
        self.P = tr(keys, Xf, yf, wf, cut, Xv, yv, vm)
        return self

    def predict(self, X):
        Xs = jnp.asarray(self.sx.fwd(X, 4))
        return np.asarray(jax.vmap(lambda p: self._fwd(p, Xs))(self.P), dtype=np.float64).mean(0) * self.sy.sd + self.sy.mu


class XGBv(W.multi_xgb):
    def __init__(self, **params):
        self.extra = params

    def fit(self, X, Y, w):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-9
        self.c = np.ones(Y.shape[1])
        self.m = RegularizedXGBModel()
        self.m.params.update(tree_method="hist", multi_strategy="multi_output_tree", **self.extra)
        self.m.fit(X, (Y - self.mu) / self.sd, w)
        return self


MLP_CFGS = {
    "base (2L h48)": {},
    "dropout 0.1": {"dropout": 0.1},
    "dropout 0.2": {"dropout": 0.2},
    "3 layers": {"n_layers": 3},
    "3 layers + dropout 0.1": {"n_layers": 3, "dropout": 0.1},
    "width 96": {"hid": 96},
    "width 96 + dropout 0.2": {"hid": 96, "dropout": 0.2},
    "3L w96 do0.2": {"n_layers": 3, "hid": 96, "dropout": 0.2},
    "weight decay 3e-2": {"wd": 3e-2},
    "input noise 0.15": {"x_noise": 0.15},
    "steps 1000": {"n_steps": 1000},
}
XGB_CFGS = {
    "base (d3 eta.03)": {},
    "depth 2": {"max_depth": 2},
    "depth 4": {"max_depth": 4},
    "eta 0.06": {"eta": 0.06},
    "colsample 0.4": {"colsample_bytree": 0.4},
}


def main() -> int:
    t0 = time.time()
    W.K = 7
    cfg = DeltaDAMConfig()
    df, cols, _ = W.load()
    X = df.select(cols).to_numpy().astype(np.float64)
    Y = df.select([f"y{k}" for k in range(1, 8)]).to_numpy().astype(np.float64)
    dates = df["date"].to_list()
    fl, d_ord = W.folds(dates, dt.date(2023, 1, 1))
    n = len(dates)
    preds: dict[str, np.ndarray] = {}

    def run(name, make):
        P = np.full((n, 7), np.nan)
        for fi, (_, tr, te) in enumerate(fl):
            P[te] = make(fi).fit(X[tr], Y[tr], ew_weights(d_ord[tr], cfg.ew_half_life_days)).predict(X[te]).reshape(-1, 7)
        preds[name] = P
        print(f"  {name:<28} [{time.time() - t0:.0f}s]", flush=True)

    for nm, c in XGB_CFGS.items():
        run(f"xgb | {nm}", lambda fi, c=c: XGBv(**c))
    for nm, c in MLP_CFGS.items():
        kw = dict(n_ens=cfg.mlp_n_ens, hid=cfg.mlp_hid, n_steps=cfg.mlp_steps) | {k: v for k, v in c.items() if k not in ("n_layers", "dropout")}
        run(f"mlp | {nm}", lambda fi, c=c, kw=kw: DeepMLP(n_layers=c.get("n_layers", 2), dropout=c.get("dropout", 0.0), seed=cfg.stage1_seed + fi, **kw))

    dd = np.array(dates)
    ok = ~np.isnan(preds["xgb | base (d3 eta.03)"][:, 0])
    sel = ok & (dd >= dt.date(2024, 1, 1)) & (dd < dt.date(2026, 1, 1))
    hold = ok & (dd >= dt.date(2026, 1, 1))
    bx, bm = preds["xgb | base (d3 eta.03)"], preds["mlp | base (2L h48)"]
    rows = []
    for name, P in preds.items():
        blend = 0.5 * (P + (bm if name.startswith("xgb") else bx))
        for part, M in (("alone", P), ("blend", blend)):
            e_s, e_h = np.abs(Y[sel] - M[sel]), np.abs(Y[hold] - M[hold])
            rows.append({"config": name, "part": part, "sel_k1": e_s[:, 0].mean(), "sel_mean_k": e_s.mean(), "sel_k7": e_s[:, 6].mean(),
                         "hold26_k1": e_h[:, 0].mean(), "hold26_mean_k": e_h.mean()})
    res = pl.DataFrame(rows).with_columns(pl.selectors.float().round(1))
    res.write_parquet(OUT)
    print(f"\nselect on 2024-2025 (n={sel.sum()}), confirm on 2026 (n={hold.sum()}); MAE ₹/MWh, Stage-1 raw branch")
    with pl.Config(tbl_rows=60, tbl_width_chars=220):
        print(res.filter(pl.col("part") == "blend").sort("sel_mean_k"))
        print(res.filter(pl.col("part") == "alone").sort("sel_mean_k"))
    print(f"saved {OUT} [{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
