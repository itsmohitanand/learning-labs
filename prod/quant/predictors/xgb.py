"""Regularized XGBoost regressor with chronological early stopping & full refit."""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from prod.quant.predictors.base import PointModel


class RegularizedXGBModel(PointModel):
    """Reusable regularized shallow-tree XGBoost regressor (chronological val split)."""

    def __init__(
        self,
        max_depth: int = 3,
        min_child_weight: float = 20.0,
        reg_lambda: float = 25.0,
        reg_alpha: float = 10.0,
        subsample: float = 0.75,
        colsample_bytree: float = 0.65,
        eta: float = 0.03,
        val_frac: float = 0.15,
        num_boost_round: int = 800,
        early_stopping_rounds: int = 40,
        seed: int = 42,
        nthread: int = 4,
    ) -> None:
        self.params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "eta": eta,
            "seed": seed,
            "nthread": nthread,
        }
        self.val_frac = val_frac
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.booster_: xgb.Booster | None = None
        self.best_ntree_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RegularizedXGBModel":
        Xa = np.asarray(X, dtype=np.float32)
        ya = np.asarray(y, dtype=np.float32)
        wa = np.ones(len(ya), dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
        cut = max(1, int(len(ya) * (1.0 - self.val_frac)))
        d_fit = xgb.DMatrix(Xa[:cut], label=ya[:cut], weight=wa[:cut])
        d_val = xgb.DMatrix(Xa[cut:], label=ya[cut:], weight=wa[cut:])
        bst = xgb.train(
            self.params,
            d_fit,
            num_boost_round=self.num_boost_round,
            evals=[(d_val, "val")],
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=False,
        )
        self.best_ntree_ = int(bst.best_iteration) + 1
        self.booster_ = xgb.train(
            self.params,
            xgb.DMatrix(Xa, label=ya, weight=wa),
            num_boost_round=self.best_ntree_,
            verbose_eval=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("RegularizedXGBModel must be fit before calling predict().")
        return self.booster_.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32))).astype(np.float64)
