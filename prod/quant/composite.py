"""DeltaDAMModel — Complete Two-Stage Probabilistic Forecaster.

Composes reusable modular blocks from `prod.quant.models`:
  - Stage 1 (Point Forecasters):  RegularizedXGBModel + JaxMLPRegressor (10-seed)
  - Stage 2B (Residual Uncertainty): JaxResidualCFM (10-seed, Student-t df=5)
      conditioned on compact `z = [y_xgb, y_nn, |y_xgb - y_nn|, vol14, d15_cap_frac]`
  - Two Equal-Weight Branches (50/50 Predictive Mixture = 2,560 pooled samples/day):
      * Branch A (Raw ΔDAM):          IdentityTransform
      * Branch B (Rank-Gauss PIT):    RankGaussTransform (sample-wise F_tr^-1 inversion!)

Can also be instantiated with ANY custom pair of `TargetTransform` branches or
point/distribution configs, and cleanly serialized with `save()` / `load()`.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prod.quant.models import (
    IdentityTransform,
    JaxMLPRegressor,
    JaxResidualCFM,
    PredictionDistribution,
    RankGaussTransform,
    RegularizedXGBModel,
    TargetTransform,
)


@dataclass(frozen=True)
class DeltaDAMConfig:
    """Hyperparameters for the production DeltaDAMModel (DeltaDAM_RawCFM_v1 primary + Rank-Gauss comparison)."""

    ew_half_life_days: float = 730.0
    mlp_n_ens: int = 10
    mlp_hid: int = 48
    mlp_steps: int = 500
    cfm_n_ens: int = 10
    cfm_hid: int = 32
    cfm_steps: int = 800
    cfm_samples_per_seed: int = 128
    cfm_heavy_df: float | None = 5.0
    stage1_seed: int = 31
    stage2_seed: int = 501


@dataclass
class _BranchState:
    """One complete Stage-1 + Stage-2B pipeline branch under a specific TargetTransform."""

    name: str
    transform: TargetTransform
    xgb: RegularizedXGBModel
    mlp: JaxMLPRegressor
    cfm: JaxResidualCFM


def ew_weights(dates_ordinal: np.ndarray, half_life_days: float = 365.0) -> np.ndarray:
    """Exponential time-decay sample weights prioritizing recent market regime."""
    age = float(dates_ordinal.max()) - dates_ordinal
    return np.exp(-np.log(2.0) * age / half_life_days)


def build_stage2_context(
    y_xgb: np.ndarray,
    y_nn: np.ndarray,
    vol14: np.ndarray,
    cap_frac: np.ndarray,
) -> np.ndarray:
    """Build compact 5-dim uncertainty conditioning vector `z_t`."""
    dis = np.abs(y_xgb - y_nn)
    return np.column_stack([y_xgb, y_nn, dis, vol14, cap_frac])


class DeltaDAMModel:
    """Complete two-stage 50/50 Mixture probabilistic ΔDAM forecaster.

    Supports both:
      - `fit_from_oof(...)` for strict zero-leakage walk-forward evaluation & training
        where Stage 2B trains strictly on Stage-1 out-of-fold predictions!
      - `predict_distribution(X, vol14, cap_frac)` for live morning inference.
    """

    name: str = "DeltaDAM_RawCFM_v1"

    def __init__(self, config: DeltaDAMConfig | None = None) -> None:
        self.config = config or DeltaDAMConfig()
        self.branches_: list[_BranchState] = []

    def fit_branch_from_oof(
        self,
        *,
        name: str,
        transform: TargetTransform,
        X_all: np.ndarray,
        y_all: np.ndarray,
        w_all: np.ndarray,
        y_xgb_oof: np.ndarray,
        y_nn_oof: np.ndarray,
        w_oof: np.ndarray,
        y_oof_true: np.ndarray,
        vol14_oof: np.ndarray,
        cap_frac_oof: np.ndarray,
        stage1_seed: int,
        stage2_seed: int,
    ) -> _BranchState:
        """Fit Stage-1 on full history (for live inference) and Stage-2B on OOF history (zero leakage)."""
        tf = transform.fit(y_all, sample_weight=w_all)
        y_all_t = tf.forward(y_all)
        xgb_m = RegularizedXGBModel().fit(X_all, y_all_t, sample_weight=w_all)
        mlp_m = JaxMLPRegressor(
            n_ens=self.config.mlp_n_ens,
            hid=self.config.mlp_hid,
            n_steps=self.config.mlp_steps,
            seed=stage1_seed,
        ).fit(X_all, y_all_t, sample_weight=w_all)

        # Stage-2B fits strictly on Stage-1 OOF residuals in the SAME transformed space
        y_oof_t = tf.forward(y_oof_true)
        y_blend_oof = 0.5 * (y_xgb_oof + y_nn_oof)
        Z_oof = build_stage2_context(y_xgb_oof, y_nn_oof, vol14_oof, cap_frac_oof)
        cfm_m = JaxResidualCFM(
            n_ens=self.config.cfm_n_ens,
            hid=self.config.cfm_hid,
            n_steps=self.config.cfm_steps,
            n_samples_per_seed=self.config.cfm_samples_per_seed,
            heavy_df=self.config.cfm_heavy_df,
            seed=stage2_seed,
        ).fit(Z_oof, y_oof_t - y_blend_oof, sample_weight=w_oof)

        return _BranchState(name=name, transform=tf, xgb=xgb_m, mlp=mlp_m, cfm=cfm_m)

    def predict_branch(
        self,
        branch: _BranchState,
        X: np.ndarray,
        *,
        vol14: np.ndarray,
        cap_frac: np.ndarray,
        y_xgb_override: np.ndarray | None = None,
        y_nn_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample `(N, M)` posterior draws in raw `₹/MWh` units from a single branch."""
        y_x = branch.xgb.predict(X) if y_xgb_override is None else y_xgb_override
        y_n = branch.mlp.predict(X) if y_nn_override is None else y_nn_override
        y_b = 0.5 * (y_x + y_n)
        Z = build_stage2_context(y_x, y_n, vol14, cap_frac)
        r_samps = branch.cfm.sample(Z)
        return branch.transform.inverse(y_b[:, None] + r_samps)

    def predict_distribution(
        self,
        X: np.ndarray,
        *,
        vol14: np.ndarray,
        cap_frac: np.ndarray,
    ) -> PredictionDistribution:
        """Pool equal-weight posterior samples from all branches (2,560 samples/day for 2 branches)."""
        if not self.branches_:
            raise RuntimeError("DeltaDAMModel has no fitted branches. Train or load() first.")
        all_samps = [
            self.predict_branch(b, X, vol14=vol14, cap_frac=cap_frac)
            for b in self.branches_
        ]
        return PredictionDistribution(samples=np.concatenate(all_samps, axis=1))

    @staticmethod
    def default_branches() -> list[tuple[str, TargetTransform]]:
        return [
            ("raw", IdentityTransform()),
            ("rank_gauss", RankGaussTransform()),
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> "DeltaDAMModel":
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
