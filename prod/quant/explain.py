"""End-to-end SHAP attributions for one MorningPulse forecast (XGBoost + NN -> CFM, both branches).

The whole DeltaDAMModel is treated as one function of its inputs: the 55 model features plus vol14 (which only
the CFM sees). Outputs explained: mu (mean predicted ΔDAM, ₹/MWh) and P(up) (share of samples above 0).

Method: permutation-sampling Shapley values (Strumbelj & Kononenko), antithetic permutations, against a
background of past days. Each sample walks from a background day to today, switching in today's value one
feature at a time in random order; a feature's attribution is its average change in the output.
Efficiency holds by construction: base (mean output over the background) + sum of attributions = today's value.

Common random numbers: the CFM draws its noise from fixed keys, and every evaluated row gets exactly the noise
today's live forecast uses (an N=1 draw, broadcast). The model is then a deterministic function, so the
attributions are not drowned in sampling noise, and f(today) equals the live mu / P(up).
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from prod.quant.feature_labels import GROUPS, display_value, label
from prod.quant.models import DeltaDAMModel
from prod.quant.models.delta_dam import build_stage2_context
from prod.quant.predictors.cfm import _sample_heun


def _cfm_noise(cfm) -> list[jnp.ndarray]:
    """The (1, n, 1) noise each ensemble member uses for a single-row forecast (same keys as cfm.sample)."""
    out = []
    for ei in range(len(cfm.params_list_)):
        ks = jax.random.split(jax.random.PRNGKey(cfm.seed * 100 + ei * 17), 4)[3]
        n = cfm.n_samples_per_seed
        if cfm.heavy_df is not None:
            kn, kc = jax.random.split(ks)
            g = jax.random.normal(kn, (1, n, 1), dtype=jnp.float32)
            chi = jax.random.gamma(kc, cfm.heavy_df / 2.0, shape=(1, n, 1), dtype=jnp.float32) * 2.0
            scale = jnp.sqrt((cfm.heavy_df - 2.0) / cfm.heavy_df)
            eps = jnp.clip(g / jnp.sqrt(chi / cfm.heavy_df + 1e-6) * scale, -5.0, 5.0)
        else:
            eps = jax.random.normal(ks, (1, n, 1), dtype=jnp.float32)
        out.append(eps)
    return out


class ForecastFunction:
    """Batched, deterministic (mu, P(up)) of a DeltaDAMModel for input rows [features..., vol14]."""

    def __init__(self, model: DeltaDAMModel, feature_cols: list[str], cap_col: str = "d15_cap_frac") -> None:
        self.model = model
        self.n_feat = len(feature_cols)
        self.cap_idx = feature_cols.index(cap_col)
        self.noise = [_cfm_noise(b.cfm) for b in model.branches_]
        self.params = [[{k: jnp.asarray(v) for k, v in p.items()} for p in b.cfm.params_list_] for b in model.branches_]

    def __call__(self, rows: np.ndarray, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
        mus, pups = [], []
        for i in range(0, len(rows), chunk):
            m, p = self._eval(rows[i:i + chunk])
            mus.append(m)
            pups.append(p)
        return np.concatenate(mus), np.concatenate(pups)

    def _eval(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = rows[:, : self.n_feat]
        vol14 = rows[:, self.n_feat]
        cap = X[:, self.cap_idx]
        n = len(rows)
        s_sum = np.zeros(n)
        s_pos = np.zeros(n)
        s_cnt = 0
        for b, noise, params in zip(self.model.branches_, self.noise, self.params):
            y_x, y_n = b.xgb.predict(X), b.mlp.predict(X)
            y_b = 0.5 * (y_x + y_n)
            Z = build_stage2_context(y_x, y_n, vol14, cap)
            cfm = b.cfm
            Zj = jnp.asarray(np.clip((Z - cfm.x_mu_) / cfm.x_sd_, -4.0, 4.0).astype(np.float32))
            for p_j, eps in zip(params, noise):
                r = np.asarray(_sample_heun(p_j, Zj, jnp.broadcast_to(eps, (n, eps.shape[1], 1))), dtype=np.float64)
                y = b.transform.inverse(y_b[:, None] + r * cfm.y_sd_ + cfm.y_mu_)
                s_sum += y.sum(axis=1)
                s_pos += (y > 0.0).sum(axis=1)
                s_cnt += y.shape[1]
        return s_sum / s_cnt, s_pos / s_cnt


def shapley_permutation(
    f: ForecastFunction,
    x: np.ndarray,
    background: np.ndarray,
    n_pairs: int = 40,
    seed: int = 0,
) -> dict:
    """Antithetic permutation Shapley values of f's two outputs at x (1-D), against background rows."""
    rng = np.random.default_rng(seed)
    m = len(x)
    perms = [rng.permutation(m) for _ in range(n_pairs)]
    perms = perms + [p[::-1] for p in perms]
    bg_idx = rng.integers(0, len(background), size=n_pairs)
    bg_idx = np.concatenate([bg_idx, bg_idx])  # each antithetic pair shares its background day
    s = len(perms)
    rank = np.empty((s, m), dtype=np.int64)
    for i, p in enumerate(perms):
        rank[i, p] = np.arange(m)
    steps = np.arange(m + 1)[None, :, None]
    mask = rank[:, None, :] < steps  # (s, m+1, m): feature already switched to today's value at step k
    rows = np.where(mask, x[None, None, :], background[bg_idx][:, None, :]).reshape(-1, m)
    mu, pup = f(rows)
    mu, pup = mu.reshape(s, m + 1), pup.reshape(s, m + 1)
    order = np.stack(perms)  # feature switched in at step k+1
    phi_mu = np.zeros((s, m))
    phi_p = np.zeros((s, m))
    np.put_along_axis(phi_mu, order, np.diff(mu, axis=1), axis=1)
    np.put_along_axis(phi_p, order, np.diff(pup, axis=1), axis=1)
    pair_mu = 0.5 * (phi_mu[:n_pairs] + phi_mu[n_pairs:])
    pair_p = 0.5 * (phi_p[:n_pairs] + phi_p[n_pairs:])
    return {
        "phi_mu": pair_mu.mean(0), "phi_p": pair_p.mean(0),
        "se_mu": pair_mu.std(0, ddof=1) / np.sqrt(n_pairs), "se_p": pair_p.std(0, ddof=1) / np.sqrt(n_pairs),
        "base_mu": float(mu[:, 0].mean()), "base_p": float(pup[:, 0].mean()),
        "f_mu": float(mu[0, -1]), "f_p": float(pup[0, -1]), "n_evals": int(rows.shape[0]),
        "pair_mu": pair_mu, "pair_p": pair_p,
    }


def explain_forecast(
    model: DeltaDAMModel,
    feature_cols: list[str],
    x_today: np.ndarray,
    vol14_today: float,
    X_hist: np.ndarray,
    vol14_hist: np.ndarray,
    *,
    n_background: int = 64,
    n_pairs: int = 40,
    seed: int = 0,
    trade_date=None,
) -> dict:
    """SHAP attributions of today's mu and P(up), features sorted by |contribution to mu|."""
    t0 = time.time()
    names = list(feature_cols) + ["vol14_ddam"]
    x = np.append(np.asarray(x_today, dtype=np.float64), float(vol14_today))
    hist = np.column_stack([X_hist, vol14_hist]).astype(np.float64)
    hist = hist[np.isfinite(hist).all(axis=1)]
    rng = np.random.default_rng(seed)
    bg = hist[rng.choice(len(hist), size=min(n_background, len(hist)), replace=False)]
    f = ForecastFunction(model, feature_cols)
    r = shapley_permutation(f, x, bg, n_pairs=n_pairs, seed=seed)
    rows = [
        {"feature": nm, "value": float(v), "bg_median": float(np.median(bg[:, j])),
         "mu": round(float(r["phi_mu"][j]), 2), "mu_se": round(float(r["se_mu"][j]), 2),
         "p_up": round(float(r["phi_p"][j]), 4), "p_up_se": round(float(r["se_p"][j]), 4)}
        for j, (nm, v) in enumerate(zip(names, x))
    ]
    rows.sort(key=lambda d: -abs(d["mu"]))
    display = grouped_display(names, x, r["pair_mu"], r["pair_p"], trade_date)
    return {
        "method": "permutation SHAP, antithetic, end-to-end (XGB + NN -> CFM, both branches), common random numbers",
        "base_mu": round(r["base_mu"], 2), "mu": round(r["f_mu"], 2),
        "base_p_up": round(r["base_p"], 4), "p_up": round(r["f_p"], 4),
        "n_background": int(len(bg)), "n_permutations": 2 * n_pairs, "n_evals": r["n_evals"],
        "seconds": round(time.time() - t0, 1),
        "features": rows,
        "display": display,
    }


def grouped_display(names, x, pair_mu, pair_p, trade_date=None) -> list[dict]:
    """Readable rows: one-hot calendar columns merged into one fact (group value = sum of members' values,
    error from the per-sample sums), others renamed. Sorted by |contribution to mu|."""
    idx = {n: i for i, n in enumerate(names)}
    values = {n: float(v) for n, v in zip(names, x)}
    in_group = {m for members in GROUPS.values() for m in members}
    items = [(g, [idx[m] for m in members if m in idx]) for g, members in GROUPS.items()]
    items += [(n, [idx[n]]) for n in names if n not in in_group]
    n_pairs = pair_mu.shape[0]
    out = []
    for name, cols in items:
        if not cols:
            continue
        pm, pp = pair_mu[:, cols].sum(1), pair_p[:, cols].sum(1)
        out.append({
            "name": name if name in GROUPS else label(name), "key": name,
            "value": display_value(name, values, trade_date),
            "mu": round(float(pm.mean()), 2), "mu_se": round(float(pm.std(ddof=1) / np.sqrt(n_pairs)), 2),
            "p_up": round(float(pp.mean()), 4), "p_up_se": round(float(pp.std(ddof=1) / np.sqrt(n_pairs)), 4),
        })
    out.sort(key=lambda d: -abs(d["mu"]))
    return out


def explain_forecast_seeds(
    model: DeltaDAMModel,
    feature_cols: list[str],
    x_today: np.ndarray,
    vol14_today: float,
    X_hist: np.ndarray,
    vol14_hist: np.ndarray,
    *,
    n_seeds: int = 10,
    pairs_per_seed: int = 8,
    n_background: int = 64,
    trade_date=None,
) -> dict:
    """explain_forecast repeated over seeds (each its own background days and permutations), combined.

    Per readable row: mean over seeds, `seeds` (each seed's value) and `mu_se` = sd across seeds / sqrt(n_seeds),
    the uncertainty of the mean, covering both background choice and permutation sampling.
    """
    t0 = time.time()
    runs = [
        explain_forecast(model, feature_cols, x_today, vol14_today, X_hist, vol14_hist,
                         n_background=n_background, n_pairs=pairs_per_seed, seed=s, trade_date=trade_date)
        for s in range(n_seeds)
    ]
    k = np.sqrt(n_seeds)
    display = []
    for row in runs[0]["display"]:
        mu = np.array([next(d["mu"] for d in r["display"] if d["name"] == row["name"]) for r in runs])
        pu = np.array([next(d["p_up"] for d in r["display"] if d["name"] == row["name"]) for r in runs])
        display.append({**row, "mu": round(float(mu.mean()), 2), "mu_se": round(float(mu.std(ddof=1) / k), 2),
                        "p_up": round(float(pu.mean()), 4), "p_up_se": round(float(pu.std(ddof=1) / k), 4),
                        "seeds": [round(float(v), 1) for v in mu]})
    display.sort(key=lambda d: -abs(d["mu"]))
    base = np.array([r["base_mu"] for r in runs])
    base_p = np.array([r["base_p_up"] for r in runs])
    return {
        "method": f"permutation SHAP, end-to-end, {n_seeds} seeds x {2 * pairs_per_seed} antithetic permutations, "
                  f"{n_background} background days per seed, common random numbers",
        "base_mu": round(float(base.mean()), 2), "base_mu_se": round(float(base.std(ddof=1) / k), 2),
        "mu": runs[0]["mu"], "base_p_up": round(float(base_p.mean()), 4), "p_up": runs[0]["p_up"],
        "n_background": n_background, "n_seeds": n_seeds, "n_permutations": 2 * pairs_per_seed * n_seeds,
        "n_evals": int(sum(r["n_evals"] for r in runs)), "seconds": round(time.time() - t0, 1),
        "display": display,
    }
