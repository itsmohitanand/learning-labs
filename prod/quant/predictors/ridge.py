"""Pure-JAX exponentially weighted Ridge regression (used for calendar baselines & linear blends)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from prod.quant.predictors.base import PointModel


class JaxEWRidgeModel(PointModel):
    """Standardized weighted Ridge regression solved cleanly in closed form via JAX."""

    def __init__(self, l2_alpha: float = 15.0) -> None:
        self.l2_alpha = l2_alpha
        self.x_mu_: np.ndarray | None = None
        self.x_sd_: np.ndarray | None = None
        self.y_mu_: float = 0.0
        self.beta_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "JaxEWRidgeModel":
        Xa = jnp.asarray(X, dtype=jnp.float32)
        ya = jnp.asarray(y, dtype=jnp.float32)
        w = jnp.ones(Xa.shape[0], dtype=jnp.float32) if sample_weight is None else jnp.asarray(sample_weight, dtype=jnp.float32)
        wn = w / (jnp.sum(w) + 1e-12)
        x_mu = jnp.sum(wn[:, None] * Xa, axis=0)
        x_sd = jnp.sqrt(jnp.sum(wn[:, None] * (Xa - x_mu) ** 2, axis=0)) + 1e-6
        y_mu = jnp.sum(wn * ya)
        Xs = (Xa - x_mu) / x_sd
        ys = ya - y_mu
        sw = jnp.sqrt(w)[:, None]
        Xw = Xs * sw
        yw = ys * jnp.sqrt(w)
        eye = jnp.eye(Xa.shape[1], dtype=jnp.float32) * float(self.l2_alpha)
        beta = jnp.linalg.solve(Xw.T @ Xw + eye, Xw.T @ yw)
        self.x_mu_ = np.asarray(x_mu, dtype=np.float64)
        self.x_sd_ = np.asarray(x_sd, dtype=np.float64)
        self.y_mu_ = float(y_mu)
        self.beta_ = np.asarray(beta, dtype=np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.beta_ is None or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError("JaxEWRidgeModel must be fit before calling predict().")
        Xs = (np.asarray(X, dtype=np.float64) - self.x_mu_) / self.x_sd_
        return Xs @ self.beta_ + self.y_mu_
