"""OvernightJumpXGB — Regularized XGBoost forecaster for MCX overnight jump (Close(t-1) -> 10:00 IST)."""

from __future__ import annotations

import datetime as dt
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from prod.quant.features import build_feature_table
from prod.tech.config import IEX_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather


@dataclass(frozen=True)
class OvernightJumpConfig:
    """Anti-overfit Reg3 hyperparameters for OvernightJumpXGB."""

    max_depth: int = 2
    eta: float = 0.03
    reg_lambda: float = 25.0
    min_child_weight: float = 10.0
    colsample_bytree: float = 0.5
    subsample: float = 0.75
    n_estimators: int = 120
    seed: int = 42


def compute_live_eve_rtm(iex: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Aggregate cleared <= 22:45 IST RTM-DAM spreads per date for 23:20 IST inference."""
    d15 = iex["dam_15min"].select(["date", "block_idx", "hr", pl.col("mcp_rs_mwh").alias("d_mcp")])
    r15 = iex["rtm_15min"].select([
        "date", "block_idx",
        pl.col("mcp_rs_mwh").alias("r_mcp"),
        pl.col("is_cap").cast(pl.Float64).alias("r_cap"),
    ])
    return (
        d15.join(r15, on=["date", "block_idx"], how="inner")
        .filter(pl.col("hr") <= 22)
        .with_columns((pl.col("r_mcp") - pl.col("d_mcp")).alias("spd"))
        .group_by("date")
        .agg(
            pl.col("spd").mean().alias("rtm_day_spd_live"),
            pl.col("spd").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 22)).mean().alias("rtm_eve_spd_live"),
            pl.col("spd").filter((pl.col("hr") >= 21) & (pl.col("hr") <= 22)).mean().alias("rtm_late_spd_live"),
            pl.col("r_cap").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 22)).mean().alias("rtm_eve_cap_live"),
        )
        .rename({"date": "prev_date"})
    )


def compute_dam_with_mtd(dam_daily: pl.DataFrame) -> pl.DataFrame:
    """Compute causal MTD DDR and daily DAM delta."""
    return (
        dam_daily.sort("date")
        .with_columns(
            pl.col("date").dt.year().alias("yr"),
            pl.col("date").dt.month().alias("mo"),
            (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("pv"),
        )
        .with_columns(
            (pl.col("pv").cum_sum().over(["yr", "mo"]) / pl.col("mcv_mwh").cum_sum().over(["yr", "mo"])).alias("mtd_ddr"),
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_ddam_t"),
            pl.col("mcp_rs_mwh").alias("dam_t"),
        )
        .select(["date", "dam_t", "dam_ddam_t", "mtd_ddr"])
    )


def build_oj_training_panel(
    iex_dir: Path = IEX_DIR,
    weather_dir: Path = WEATHER_DIR,
    psp_dir: Path = PSP_DIR,
    tick_dir: Path = TICK_DIR,
) -> tuple[pl.DataFrame, list[str]]:
    """Build historical MCX overnight-jump panel (`Close(t-1) -> 10:00 IST`)."""
    iex = load_iex_bundle(iex_dir)
    wx = load_psp_weighted_weather(weather_dir, psp_dir)
    df_f, fcols, _ = build_feature_table(iex, wx, require_target=False)
    rtm_live = compute_live_eve_rtm(iex)
    dam_d = compute_dam_with_mtd(iex["dam_daily"])

    mcx = (
        load_mcx_rank1_panel(tick_dir)
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("close_mid").shift(1).over("ticker").alias("prev_close_mid"),
            pl.col("cb").shift(1).over("ticker").alias("prev_cb"),
            pl.col("ca").shift(1).over("ticker").alias("prev_ca"),
            (0.5 * (pl.col("b10") + pl.col("a10"))).alias("mid10"),
            pl.col("date").shift(1).over("ticker").alias("prev_date"),
            (pl.col("close_mid").shift(1).over("ticker") - (0.5 * (pl.col("b10") + pl.col("a10"))).shift(1).over("ticker")).alias("prev_intraday_chg"),
            pl.col("in_deliv").shift(1).over("ticker").cast(pl.Float64).alias("prev_in_deliv"),
        )
        .with_columns(
            (pl.col("mid10") - pl.col("prev_close_mid")).alias("target_on_jump"),
            (pl.col("expiry") - pl.col("date")).dt.total_days().cast(pl.Float64).alias("dte"),
        )
        .filter(
            pl.col("target_on_jump").is_finite()
            & pl.col("prev_cb").is_finite()
            & pl.col("prev_ca").is_finite()
            & pl.col("b10").is_finite()
            & pl.col("a10").is_finite()
        )
    )

    feat_t1 = df_f.select(["date"] + fcols).rename({"date": "prev_date"})
    panel = (
        mcx.join(feat_t1, on="prev_date", how="inner")
        .join(rtm_live, on="prev_date", how="left")
        .join(dam_d.select(["date", "dam_t", "dam_ddam_t"]), on="date", how="inner")
        .join(dam_d.select([pl.col("date").alias("prev_date"), pl.col("mtd_ddr").alias("prev_mtd_ddr")]), on="prev_date", how="inner")
        .sort("date")
        .with_columns(
            (pl.col("dam_t") - pl.col("prev_close_mid")).alias("dam_vs_mcx_basis"),
            (pl.col("prev_mtd_ddr") - pl.col("prev_close_mid")).alias("mtd_ddr_vs_mcx"),
        )
    )
    cols = fcols + [
        "dam_ddam_t", "dam_vs_mcx_basis", "mtd_ddr_vs_mcx",
        "prev_intraday_chg", "prev_in_deliv", "dte",
        "rtm_day_spd_live", "rtm_eve_spd_live", "rtm_late_spd_live", "rtm_eve_cap_live",
    ]
    return panel, cols


class OvernightJumpModel:
    """Regularized XGBoost model predicting overnight MCX jump (`Close(t-1) -> 10:00 IST`)."""

    name: str = "OvernightJumpXGB"

    def __init__(self, config: OvernightJumpConfig | None = None) -> None:
        self.config = config or OvernightJumpConfig()
        self.feature_cols_: list[str] = []
        self.booster_: xgb.Booster | None = None
        self.trained_at_: str = ""
        self.n_train_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, feature_cols: list[str]) -> "OvernightJumpModel":
        c = self.config
        params = {
            "objective": "reg:squarederror",
            "max_depth": c.max_depth,
            "eta": c.eta,
            "lambda": c.reg_lambda,
            "min_child_weight": c.min_child_weight,
            "colsample_bytree": c.colsample_bytree,
            "subsample": c.subsample,
            "seed": c.seed,
            "verbosity": 0,
        }
        self.booster_ = xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=c.n_estimators)
        self.feature_cols_ = list(feature_cols)
        self.trained_at_ = dt.datetime.now().isoformat(timespec="seconds")
        self.n_train_ = int(len(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("OvernightJumpModel must be fit or loaded before predict().")
        return np.asarray(self.booster_.predict(xgb.DMatrix(X)), dtype=np.float64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> "OvernightJumpModel":
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
