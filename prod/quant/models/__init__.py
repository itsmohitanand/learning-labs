"""Modular ML building blocks reusable across any trading strategy (Polars/NumPy/JAX/XGBoost)."""

from prod.quant.models.base import DistributionModel, PointModel, PredictionDistribution, TargetTransform
from prod.quant.models.cfm import JaxResidualCFM
from prod.quant.models.mlp import JaxMLPRegressor
from prod.quant.models.ridge import JaxEWRidgeModel
from prod.quant.models.transforms import IdentityTransform, RankGaussTransform, WinsorizeTransform
from prod.quant.models.xgb import RegularizedXGBModel

__all__ = [
    "PointModel",
    "DistributionModel",
    "TargetTransform",
    "PredictionDistribution",
    "IdentityTransform",
    "WinsorizeTransform",
    "RankGaussTransform",
    "JaxEWRidgeModel",
    "RegularizedXGBModel",
    "JaxMLPRegressor",
    "JaxResidualCFM",
]
