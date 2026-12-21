"""Zero-leakage invertible target transforms reusable across any regression or flow model."""

from __future__ import annotations

import numpy as np
from scipy import stats

from prod.quant.predictors.base import TargetTransform


class IdentityTransform(TargetTransform):
    """No-op transform (raw target units)."""

    def fit(self, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "IdentityTransform":
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64)


class WinsorizeTransform(TargetTransform):
    """Clip extreme training targets to `[p_lo, p_hi]` percentiles (fit on train fold only)."""

    def __init__(self, p_lo: float = 1.0, p_hi: float = 99.0) -> None:
        self.p_lo = p_lo
        self.p_hi = p_hi
        self.lo: float = -np.inf
        self.hi: float = np.inf

    def fit(self, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "WinsorizeTransform":
        lo, hi = np.percentile(np.asarray(y, dtype=np.float64), [self.p_lo, self.p_hi])
        self.lo, self.hi = float(lo), float(hi)
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(y, dtype=np.float64), self.lo, self.hi)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64)


class RankGaussTransform(TargetTransform):
    """Van der Waerden rank-Gaussian (PIT) transform: `g = Phi^-1(F_tr(y)) * sd_tr`.

    Outlier-robust like empirical quantiles, yet keeps smooth Gaussian tails so
    MSE/Flow-Matching geometry stays intact. Sample-wise `inverse()` avoids
    Jensen's inequality bias and preserves exact empirical fat tails.
    """

    def __init__(self, eps: float = 1e-4, weighted: bool = False) -> None:
        self.eps = eps
        self.weighted = weighted
        self.ys_: np.ndarray | None = None
        self.u_: np.ndarray | None = None
        self.sd_: float = 1.0

    def fit(self, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RankGaussTransform":
        ya = np.asarray(y, dtype=np.float64)
        order = np.argsort(ya)
        self.ys_ = ya[order]
        if self.weighted and sample_weight is not None:
            ws = np.asarray(sample_weight, dtype=np.float64)[order]
            cw = np.cumsum(ws)
            u = (cw - 0.5 * ws) / (cw[-1] + 1e-12)
        else:
            n = len(self.ys_)
            u = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / n
        self.u_ = np.clip(u, self.eps, 1.0 - self.eps)
        self.sd_ = float(np.std(ya)) + 1e-6
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        if self.ys_ is None or self.u_ is None:
            raise RuntimeError("RankGaussTransform must be fit before calling forward().")
        u_vals = np.interp(np.asarray(y, dtype=np.float64), self.ys_, self.u_, left=self.u_[0], right=self.u_[-1])
        return stats.norm.ppf(np.clip(u_vals, self.eps, 1.0 - self.eps)) * self.sd_

    def inverse(self, z: np.ndarray) -> np.ndarray:
        if self.ys_ is None or self.u_ is None:
            raise RuntimeError("RankGaussTransform must be fit before calling inverse().")
        u_hat = np.clip(stats.norm.cdf(np.asarray(z, dtype=np.float64) / self.sd_), self.eps, 1.0 - self.eps)
        return np.interp(u_hat, self.u_, self.ys_)
