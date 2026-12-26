"""Pure-JAX LayerNorm + SiLU Residual MLP Ensemble Regressor (float32, AdamW, cosine LR)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from prod.quant.predictors.base import PointModel


def layer_norm(x: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps)


def adamw_init(params: dict) -> tuple[dict, dict]:
    zeros = {k: jnp.zeros_like(v) for k, v in params.items()}
    return zeros, zeros


def adamw_step(
    params: dict,
    grads: dict,
    m: dict,
    v: dict,
    step_i: int,
    lr: float,
    wd: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[dict, dict, dict]:
    new_p, new_m, new_v = {}, {}, {}
    b1t = 1.0 - b1**step_i
    b2t = 1.0 - b2**step_i
    for k, p in params.items():
        g = jnp.clip(grads[k], -5.0, 5.0)
        mk = b1 * m[k] + (1.0 - b1) * g
        vk = b2 * v[k] + (1.0 - b2) * (g * g)
        mh = mk / b1t
        vh = vk / b2t
        decay = wd if p.ndim >= 2 else 0.0
        new_p[k] = p - lr * (mh / (jnp.sqrt(vh) + eps) + decay * p)
        new_m[k] = mk
        new_v[k] = vk
    return new_p, new_m, new_v


def _init_mlp(key: jax.Array, in_dim: int, hid: int) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)

    def gl(k, m, n, s=1.0):
        return jax.random.normal(k, (m, n), dtype=jnp.float32) * (s / jnp.sqrt(float(m)))

    return {
        "W1": gl(k1, in_dim, hid, 1.0), "b1": jnp.zeros(hid, jnp.float32),
        "W2": gl(k2, hid, hid, 1.0), "b2": jnp.zeros(hid, jnp.float32),
        "Wo": gl(k3, hid, 1, 0.1), "bo": jnp.zeros(1, jnp.float32),
    }


def _forward(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    h1 = jax.nn.silu(layer_norm(jnp.clip(x, -4.0, 4.0) @ params["W1"] + params["b1"]))
    h2 = h1 + jax.nn.silu(layer_norm(h1 @ params["W2"] + params["b2"]))
    return jnp.clip(h2 @ params["Wo"] + params["bo"], -6.0, 6.0)


def _make_fns(wd: float, x_noise: float):
    def loss_fn(params, y, x, w, key):
        xn = x + x_noise * jax.random.normal(key, x.shape, dtype=jnp.float32)
        pred = _forward(params, xn)
        sq = jnp.sum((pred - y) ** 2, axis=-1)
        return jnp.sum(w * sq) / (jnp.sum(w) + 1e-8)

    vg = jax.value_and_grad(loss_fn)

    @jax.jit
    def step_fn(params, m, v, y, x, w, key, step_i, lr):
        loss, grads = vg(params, y, x, w, key)
        return (*adamw_step(params, grads, m, v, step_i, lr, wd), loss)

    @jax.jit
    def val_fn(params, y, x):
        return jnp.mean((_forward(params, x) - y) ** 2)

    return step_fn, val_fn


_STEP_CACHE: dict[tuple[float, float], tuple] = {}  # refit_full=True path
_FIT_CACHE: dict[tuple, object] = {}


def _make_vmap_train_fn(in_dim: int, hid: int, n_steps: int, bs: int, lr: float, wd: float, x_noise: float):
    def loss_fn(params, y, x, w, key):
        xn = x + x_noise * jax.random.normal(key, x.shape, dtype=jnp.float32)
        pred = _forward(params, xn)
        sq = jnp.sum((pred - y) ** 2, axis=-1)
        return jnp.sum(w * sq) / (jnp.sum(w) + 1e-8)

    vg = jax.value_and_grad(loss_fn)

    def val_loss_fn(params, y, x, mask):
        sq = (_forward(params, x) - y) ** 2
        return jnp.sum(mask * sq) / jnp.maximum(jnp.sum(mask), 1.0)

    def train_one_seed(key, Xf, yf, wf, cut, Xv, yv, vmask):
        ki, kt = jax.random.split(key, 2)
        params0 = _init_mlp(ki, in_dim, hid)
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
                vl = val_loss_fn(p, yv, Xv, vmask)
                return jax.lax.cond(vl < bvl, lambda: (vl, s, p), lambda: (bvl, bst, bp))

            best_vl, best_step, best_p = jax.lax.cond(
                (s % 50 == 0) | (s == n_steps),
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


def _pad_to_bucket(arr: np.ndarray, bucket: int) -> np.ndarray:
    n = arr.shape[0]
    n_pad = ((n + bucket - 1) // bucket) * bucket
    if n_pad == n:
        return arr
    pad_shape = (n_pad - n,) + arr.shape[1:]
    return np.concatenate([arr, np.zeros(pad_shape, dtype=arr.dtype)], axis=0)


class JaxMLPRegressor(PointModel):
    """Reusable N-seed LayerNorm+SiLU residual MLP regressor in pure JAX."""

    def __init__(
        self,
        n_ens: int = 10,
        hid: int = 48,
        n_steps: int = 500,
        lr: float = 3e-3,
        wd: float = 1e-2,
        x_noise: float = 0.08,
        val_frac: float = 0.15,
        refit_full: bool = False,
        seed: int = 31,
    ) -> None:
        self.n_ens = n_ens
        self.hid = hid
        self.n_steps = n_steps
        self.lr = lr
        self.wd = wd
        self.x_noise = x_noise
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
        if key not in _STEP_CACHE:
            _STEP_CACHE[key] = _make_fns(self.wd, self.x_noise)
        return _STEP_CACHE[key]

    def _vmap_train(self, in_dim: int, bs: int):
        key = (in_dim, self.hid, self.n_steps, bs, self.lr, self.wd, self.x_noise)
        if key not in _FIT_CACHE:
            _FIT_CACHE[key] = _make_vmap_train_fn(in_dim, self.hid, self.n_steps, bs, self.lr, self.wd, self.x_noise)
        return _FIT_CACHE[key]

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "JaxMLPRegressor":
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        wa = np.ones(len(ya), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        ws = wa / (np.sum(wa) + 1e-12)
        self.x_mu_ = np.sum(ws[:, None] * Xa, axis=0)
        self.x_sd_ = np.sqrt(np.sum(ws[:, None] * (Xa - self.x_mu_) ** 2, axis=0)) + 1e-6
        self.y_mu_ = float(np.sum(ws * ya))
        self.y_sd_ = float(np.sqrt(np.sum(ws * (ya - self.y_mu_) ** 2))) + 1e-6

        Xtr_s = np.clip((Xa - self.x_mu_) / self.x_sd_, -4.0, 4.0).astype(np.float32)
        ytr_s = np.clip((ya - self.y_mu_) / self.y_sd_, -5.0, 5.0).astype(np.float32)[:, None]
        wtr_f = wa.astype(np.float32)

        cut = max(1, int(len(ytr_s) * (1.0 - self.val_frac)))
        n_val = max(1, len(ytr_s) - cut)
        bs = min(256, cut)

        Xf = jnp.asarray(_pad_to_bucket(Xtr_s[:cut], 512))
        yf = jnp.asarray(_pad_to_bucket(ytr_s[:cut], 512))
        wf = jnp.asarray(_pad_to_bucket(wtr_f[:cut], 512))
        Xv = jnp.asarray(_pad_to_bucket(Xtr_s[cut:], 128))
        yv = jnp.asarray(_pad_to_bucket(ytr_s[cut:], 128))
        vmask = jnp.asarray((np.arange(Xv.shape[0]) < n_val).astype(np.float32)[:, None])

        keys = jnp.stack([jax.random.PRNGKey(self.seed * 100 + ei * 17) for ei in range(self.n_ens)])
        train_fn = self._vmap_train(Xa.shape[1], bs)
        best_ps, best_steps = train_fn(keys, Xf, yf, wf, jnp.int32(cut), Xv, yv, vmask)
        best_ps_np = {k: np.asarray(v) for k, v in best_ps.items()}

        if not self.refit_full:
            self.params_list_ = [{k: v[ei] for k, v in best_ps_np.items()} for ei in range(self.n_ens)]
            return self

        step_fn, _ = self._fns()
        Xfull, yfull, wfull = jnp.asarray(Xtr_s), jnp.asarray(ytr_s), jnp.asarray(wtr_f)
        self.params_list_ = []
        for ei in range(self.n_ens):
            ki2, kt2 = jax.random.split(jax.random.PRNGKey(self.seed * 100 + ei * 17), 2)
            params_f = _init_mlp(ki2, Xa.shape[1], self.hid)
            mf, vf = adamw_init(params_f)
            for s in range(1, int(best_steps[ei]) + 1):
                kt2, sk = jax.random.split(kt2)
                lr_s = float(self.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * s / self.n_steps))))
                bs_f = min(256, int(Xfull.shape[0]))
                bi = jax.random.randint(sk, (bs_f,), 0, Xfull.shape[0])
                params_f, mf, vf, _ = step_fn(params_f, mf, vf, yfull[bi], Xfull[bi], wfull[bi], sk, s, lr_s)
            self.params_list_.append({k: np.asarray(val) for k, val in params_f.items()})
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.params_list_ or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError("JaxMLPRegressor must be fit before calling predict().")
        Xte_s = jnp.asarray(np.clip((np.asarray(X, dtype=np.float64) - self.x_mu_) / self.x_sd_, -4.0, 4.0).astype(np.float32))
        preds = []
        for p_np in self.params_list_:
            p_j = {k: jnp.asarray(v) for k, v in p_np.items()}
            preds.append(np.asarray(_forward(p_j, Xte_s), dtype=np.float64)[:, 0] * self.y_sd_ + self.y_mu_)
        return np.mean(preds, axis=0)
