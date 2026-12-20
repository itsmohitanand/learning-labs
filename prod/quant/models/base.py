"""Core abstract interfaces & predictive distribution container for modular quant models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PredictionDistribution:
    """Empirical posterior samples + summary statistics for a batch of forecasts `(N, M)`."""

    samples: np.ndarray  # shape (N, M) in target units (e.g. ₹/MWh)

    @property
    def mean(self) -> np.ndarray:
        return self.samples.mean(axis=1)

    @property
    def std(self) -> np.ndarray:
        return self.samples.std(axis=1)

    @property
    def p_pos(self) -> np.ndarray:
        return (self.samples > 0.0).mean(axis=1)

    @property
    def p_win(self) -> np.ndarray:
        pp = self.p_pos
        return np.maximum(pp, 1.0 - pp)

    @property
    def z_score(self) -> np.ndarray:
        return self.mean / (self.std + 1e-6)

    def quantiles(self, q: list[float] | tuple[float, ...]) -> np.ndarray:
        """Return percentiles `q` (in 0..100) with shape `(len(q), N)`."""
        return np.percentile(self.samples, q, axis=1)


class TargetTransform(ABC):
    """Strictly fold-fitted invertible target transform (zero lookahead)."""

    @abstractmethod
    def fit(self, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "TargetTransform":
        """Fit transform parameters on training targets only."""

    @abstractmethod
    def forward(self, y: np.ndarray) -> np.ndarray:
        """Map raw targets -> transformed training space."""

    @abstractmethod
    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Map transformed predictions or samples back to raw units."""


class PointModel(ABC):
    """Common fit/predict interface for deterministic point forecasters (XGB, MLP, Ridge)."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "PointModel":
        """Fit on `(X, y)` with optional exponential-decay sample weights."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict point estimates with shape `(N,)`."""


class DistributionModel(ABC):
    """Common fit/sample interface for conditional generative / probabilistic models (CFM)."""

    @abstractmethod
    def fit(self, Z: np.ndarray, r: np.ndarray, sample_weight: np.ndarray | None = None) -> "DistributionModel":
        """Fit conditional distribution `p(r | Z)`."""

    @abstractmethod
    def sample(self, Z: np.ndarray) -> np.ndarray:
        """Return predictive samples with shape `(N, M)`."""
