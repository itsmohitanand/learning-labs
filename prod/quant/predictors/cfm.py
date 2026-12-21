"""Pure-JAX Conditional Flow Matching (CFM) Residual Distribution Model.

Supports Gaussian N(0,1) or standardized heavy-tail Student-t(df) base noise,
LayerNorm-stabilized velocity field, cosine AdamW, and Heun 2nd-order ODE sampling.
Reusable as Stage 2 uncertainty model for ANY Stage-1 point predictor!
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from prod.quant.predictors.base import DistributionModel
from prod.quant.predictors.mlp import _pad_to_bucket, adamw_init, adamw_step, layer_norm


def _time_embed(tau: jnp.ndarray) -> jnp.ndarray:
    freqs = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32) * jnp.pi
    ang = tau * freqs
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


def _init_vel_mlp(key: jax.Array, in_dim: int, hid: int) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)

    def gl(k, m, n, s=1.0):
        return jax.random.normal(k, (m, n), dtype=jnp.float32) * (s / jnp.sqrt(float(m)))

    return {
        "W1": gl(k1, in_dim, hid, 1.0), "b1": jnp.zeros(hid, jnp.float32),
        "W2": gl(k2, hid, hid, 1.0), "b2": jnp.zeros(hid, jnp.float32),
        "Wo": gl(k3, hid, 1, 0.1), "bo": jnp.zeros(1, jnp.float32),
    }


def _vel_forward(params: dict, r_tau: jnp.ndarray, tau: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    xc = jnp.clip(x, -4.0, 4.0)
    inp = jnp.concatenate([r_tau, _time_embed(tau), xc], axis=-1)
    h1 = jax.nn.silu(layer_norm(inp @ params["W1"] + params["b1"]))
    h2 = h1 + jax.nn.silu(layer_norm(h1 @ params["W2"] + params["b2"]))
    return jnp.clip(h2 @ params["Wo"] + params["bo"], -10.0, 10.0)


@jax.jit
def _sample_heun(params: dict, x_cond: jnp.ndarray, eps: jnp.ndarray) -> jnp.ndarray:
    """2nd-order Heun ODE integration (`16` steps) from `tau=0` -> `tau=1`."""
    n_steps = 16
    dt = jnp.float32(1.0 / n_steps)
    xb = jnp.broadcast_to(x_cond[:, None, :], (x_cond.shape[0], eps.shape[1], x_cond.shape[1]))

    def body(i, y):
        t0 = jnp.full((y.shape[0], y.shape[1], 1), i * dt, dtype=jnp.float32)
        t1 = t0 + dt
        v0 = _vel_forward(params, y, t0, xb)
        y_e = jnp.clip(y + dt * v0, -6.0, 6.0)
        v1 = _vel_forward(params, y_e, t1, xb)
        return jnp.clip(y + 0.5 * dt * (v0 + v1), -6.0, 6.0)

    return jax.lax.fori_loop(0, n_steps, body, eps)[..., 0]


def _make_cfm_fns(wd: float, x_noise: float):
    def loss_fn(params, y1, x, w, key):
        k1, k2, k3 = jax.random.split(key, 3)
        y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
        tau = jax.random.uniform(k2, y1.shape, dtype=jnp.float32)
        xn = x + x_noise * jax.random.normal(k3, x.shape, dtype=jnp.float32)
        yt = (1.0 - tau) * y0 + tau * y1
        u_target = y1 - y0
        v_pred = _vel_forward(params, yt, tau, xn)
        sq = jnp.sum((v_pred - u_target) ** 2, axis=-1)
        return jnp.sum(w * sq) / (jnp.sum(w) + 1e-8)

    vg = jax.value_and_grad(loss_fn)

    @jax.jit
    def step_fn(params, m, v, y1, x, w, key, step_i, lr):
        loss, grads = vg(params, y1, x, w, key)
        return (*adamw_step(params, grads, m, v, step_i, lr, wd), loss)

    @jax.jit
    def val_fn(params, y1, x, key):
        k1, k2 = jax.random.split(key, 2)
        y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
        tau = jax.random.uniform(k2, y1.shape, dtype=jnp.float32)
        yt = (1.0 - tau) * y0 + tau * y1
        return jnp.mean((_vel_forward(params, yt, tau, x) - (y1 - y0)) ** 2)

    return step_fn, val_fn


_CFM_CACHE: dict[tuple[float, float], tuple] = {}
_CFM_FIT_CACHE: dict[tuple, object] = {}


def _make_vmap_cfm_fn(in_dim: int, hid: int, n_steps: int, bs: int, lr: float, wd: float, x_noise: float):
    def loss_fn(params, y1, x, w, key):
        k1, k2, k3 = jax.random.split(key, 3)
        y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
        tau = jax.random.uniform(k2, y1.shape, dtype=jnp.float32)
        xn = x + x_noise * jax.random.normal(k3, x.shape, dtype=jnp.float32)
        yt = (1.0 - tau) * y0 + tau * y1
        u_target = y1 - y0
        v_pred = _vel_forward(params, yt, tau, xn)
        sq = jnp.sum((v_pred - u_target) ** 2, axis=-1)
        return jnp.sum(w * sq) / (jnp.sum(w) + 1e-8)

    vg = jax.value_and_grad(loss_fn)

    def val_loss_fn(params, y1, x, key, mask):
        k1, k2 = jax.random.split(key, 2)
        y0 = jax.random.normal(k1, y1.shape, dtype=jnp.float32)
        tau = jax.random.uniform(k2, y1.shape, dtype=jnp.float32)
        yt = (1.0 - tau) * y0 + tau * y1
        sq = (_vel_forward(params, yt, tau, x) - (y1 - y0)) ** 2
        return jnp.sum(mask * sq) / jnp.maximum(jnp.sum(mask), 1.0)

    def train_one_seed(key, Xf, yf, wf, cut, Xv, yv, vmask):
        ki, kt, kv = jax.random.split(key, 3)
        params0 = _init_vel_mlp(ki, in_dim, hid)
        m0, v0 = adamw_init(params0)
        init_carry = (params0, m0, v0, kt, jnp.float32(1e9), jnp.int32(n_steps), params0)

        def scan_body(carry, s):
            params, m, v, kt_c, best_vl, best_step, best_p = carry
            kt_c, sk = jax.random.split(kt_c)
            lr_s = jnp.float32(lr) * (0.1 + 0.9 * 0.5 * (1.0 + jnp.cos(jnp.pi * jnp.float32(s) / jnp.float32(n_steps))))
            bi = jax.random.randint(sk, (bs,), 0, cut)
            loss, grads = vg(params, yf[bi], Xf[bi], wf[bi], sk)
            params, m, v = adamw_step(params, grads, m, v, s, lr_s, wd)

            def check_val(args):
                p, bvl, bst, bp = args
                vl = val_loss_fn(p, yv, Xv, kv, vmask)
                return jax.lax.cond(vl < bvl, lambda: (vl, s, p), lambda: (bvl, bst, bp))

            best_vl, best_step, best_p = jax.lax.cond(
                (s % 75 == 0) | (s == n_steps),
                check_val,
                lambda args: (args[1], args[2], args[3]),
                (params, best_vl, best_step, best_p),
            )
            return (params, m, v, kt_c, best_vl, best_step, best_p), None

        (_, _, _, _, _, best_step, best_p), _ = jax.lax.scan(
            scan_body, init_carry, jnp.arange(1, n_steps + 1, dtype=jnp.int32)
        )
        return best_p, best_step

    return jax.jit(jax.vmap(train_one_seed, in_axes=(0, None, None, None, None, None, None, None)))


class JaxResidualCFM(DistributionModel):
    """Reusable N-seed Residual Conditional Flow Matching distribution model."""

    def __init__(
        self,
        n_ens: int = 10,
        hid: int = 32,
        n_steps: int = 800,
        n_samples_per_seed: int = 128,
        lr: float = 3e-3,
        wd: float = 3e-3,
        x_noise: float = 0.03,
        heavy_df: float | None = 5.0,
        val_frac: float = 0.15,
        refit_full: bool = False,
        seed: int = 501,
    ) -> None:
        self.n_ens = n_ens
        self.hid = hid
        self.n_steps = n_steps
        self.n_samples_per_seed = n_samples_per_seed
        self.lr = lr
        self.wd = wd
        self.x_noise = x_noise
        self.heavy_df = heavy_df
        self.val_frac = val_frac
        self.refit_full = refit_full
        self.seed = seed
        self.x_mu_: np.ndarray | None = None
        self.x_sd_: np.ndarray | None = None
        self.y_mu_: float = 0.0
        self.y_sd_: float = 1.0
        self.params_list_: list[dict] = []

    def _fns(self):
        key = (self.wd, self.x_noise)
        if key not in _CFM_CACHE:
            _CFM_CACHE[key] = _make_cfm_fns(self.wd, self.x_noise)
        return _CFM_CACHE[key]

    def _vmap_train(self, in_dim: int, bs: int):
        key = (in_dim, self.hid, self.n_steps, bs, self.lr, self.wd, self.x_noise)
        if key not in _CFM_FIT_CACHE:
            _CFM_FIT_CACHE[key] = _make_vmap_cfm_fn(in_dim, self.hid, self.n_steps, bs, self.lr, self.wd, self.x_noise)
        return _CFM_FIT_CACHE[key]

    def fit(self, Z: np.ndarray, r: np.ndarray, sample_weight: np.ndarray | None = None) -> "JaxResidualCFM":
        Za = np.asarray(Z, dtype=np.float64)
        ra = np.asarray(r, dtype=np.float64)
        wa = np.ones(len(ra), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        ws = wa / (np.sum(wa) + 1e-12)
        self.x_mu_ = np.sum(ws[:, None] * Za, axis=0)
        self.x_sd_ = np.sqrt(np.sum(ws[:, None] * (Za - self.x_mu_) ** 2, axis=0)) + 1e-6
        self.y_mu_ = float(np.sum(ws * ra))
        self.y_sd_ = float(np.sqrt(np.sum(ws * (ra - self.y_mu_) ** 2))) + 1e-6

        Xtr_s = np.clip((Za - self.x_mu_) / self.x_sd_, -4.0, 4.0).astype(np.float32)
        ytr_s = np.clip((ra - self.y_mu_) / self.y_sd_, -5.0, 5.0).astype(np.float32)[:, None]
        wtr_f = wa.astype(np.float32)
        cut = max(1, int(len(ytr_s) * (1.0 - self.val_frac)))
        n_val = max(1, len(ytr_s) - cut)
        bs = min(256, cut)
        in_dim = Za.shape[1] + 1 + 8

        Xf = jnp.asarray(_pad_to_bucket(Xtr_s[:cut], 512))
        yf = jnp.asarray(_pad_to_bucket(ytr_s[:cut], 512))
        wf = jnp.asarray(_pad_to_bucket(wtr_f[:cut], 512))
        Xv = jnp.asarray(_pad_to_bucket(Xtr_s[cut:], 128))
        yv = jnp.asarray(_pad_to_bucket(ytr_s[cut:], 128))
        vmask = jnp.asarray((np.arange(Xv.shape[0]) < n_val).astype(np.float32)[:, None])

        keys = jnp.stack([jax.random.PRNGKey(self.seed * 100 + ei * 17) for ei in range(self.n_ens)])
        train_fn = self._vmap_train(in_dim, bs)
        best_ps, best_steps = train_fn(keys, Xf, yf, wf, jnp.int32(cut), Xv, yv, vmask)
        best_ps_np = {k: np.asarray(v) for k, v in best_ps.items()}

        if not self.refit_full:
            self.params_list_ = [{k: v[ei] for k, v in best_ps_np.items()} for ei in range(self.n_ens)]
            return self

        step_fn, _ = self._fns()
        Xfull, yfull, wfull = jnp.asarray(Xtr_s), jnp.asarray(ytr_s), jnp.asarray(wtr_f)
        self.params_list_ = []
        for ei in range(self.n_ens):
            ki2, kt2, _ = jax.random.split(jax.random.PRNGKey(self.seed * 100 + ei * 17), 3)
            params_f = _init_vel_mlp(ki2, in_dim, self.hid)
            mf, vf = adamw_init(params_f)
            for s in range(1, int(best_steps[ei]) + 1):
                kt2, sk = jax.random.split(kt2)
                lr_s = float(self.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * s / self.n_steps))))
                bs_f = min(256, int(Xfull.shape[0]))
                bi = jax.random.randint(sk, (bs_f,), 0, Xfull.shape[0])
                params_f, mf, vf, _ = step_fn(params_f, mf, vf, yfull[bi], Xfull[bi], wfull[bi], sk, s, lr_s)
            self.params_list_.append({k: np.asarray(val) for k, val in params_f.items()})
        return self

    def sample(self, Z: np.ndarray) -> np.ndarray:
        if not self.params_list_ or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError("JaxResidualCFM must be fit before calling sample().")
        Xte_j = jnp.asarray(np.clip((np.asarray(Z, dtype=np.float64) - self.x_mu_) / self.x_sd_, -4.0, 4.0).astype(np.float32))
        all_s = []
        for ei, p_np in enumerate(self.params_list_):
            p_j = {k: jnp.asarray(v) for k, v in p_np.items()}
            ks = jax.random.split(jax.random.PRNGKey(self.seed * 100 + ei * 17), 4)[3]
            if self.heavy_df is not None:
                kn, kc = jax.random.split(ks)
                g = jax.random.normal(kn, (Z.shape[0], self.n_samples_per_seed, 1), dtype=jnp.float32)
                chi = jax.random.gamma(kc, self.heavy_df / 2.0, shape=(Z.shape[0], self.n_samples_per_seed, 1), dtype=jnp.float32) * 2.0
                scale = jnp.sqrt((self.heavy_df - 2.0) / self.heavy_df)
                eps = jnp.clip(g / jnp.sqrt(chi / self.heavy_df + 1e-6) * scale, -5.0, 5.0)
            else:
                eps = jax.random.normal(ks, (Z.shape[0], self.n_samples_per_seed, 1), dtype=jnp.float32)
            samps = np.asarray(_sample_heun(p_j, Xte_j, eps), dtype=np.float64)
            all_s.append(samps * self.y_sd_ + self.y_mu_)
        return np.concatenate(all_s, axis=1)
