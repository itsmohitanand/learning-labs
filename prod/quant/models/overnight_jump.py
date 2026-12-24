"""OvernightJumpXGB — forecasts the MCX overnight move: the 23:20 IST quote on day p -> the 09:30 IST quote next trading day.

Features are only what is known at 23:20 on p (the same function builds them for training and for the live runner):
  * MorningPulse's morning features of p (all <= 10:00 of p),
  * DAM(p+1), published ~13:00 on p, its change vs DAM(p), and the month-to-date DDR up to p,
  * RTM-DAM spreads cleared up to 22:45 of p,
  * market: tonight's mid vs DAM(p+1) and vs MTD DDR, p's 09:30 -> 23:20 change, days to expiry from p, delivery month,
  * nights until the exit day (1 on weeknights, 3 Fri->Mon, more over holidays; live uses the next weekday).
Earlier versions used DAM(d) of the exit day (on a Monday that is Sunday's print: lookahead) and a hardcoded expiry.

Production models are month-aligned like MorningPulse: the model for month M is trained on nights whose exit day is
before the 1st of M, saved as prod_models/oj_monthly_<YYYY-MM>.pkl.
"""

from __future__ import annotations

import datetime as dt
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from prod.quant.features import build_feature_table
from prod.tech.config import IEX_DIR, MODEL_ARTIFACT_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather

ENTRY_WINDOW = (23 * 60 + 10, 23 * 60 + 20)  # entry quote, IST minutes
EXIT_WINDOW = (9 * 60, 9 * 60 + 30)          # exit quote next trading day
MARKET_COLS = ["oj_ddam", "oj_dam_basis", "oj_mtd_basis", "oj_intraday", "oj_dte", "oj_in_deliv", "oj_nights"]
RTM_COLS = ["rtm_day_spd_live", "rtm_eve_spd_live", "rtm_late_spd_live", "rtm_eve_cap_live"]


@dataclass(frozen=True)
class OvernightJumpConfig:
    max_depth: int = 2
    eta: float = 0.03
    reg_lambda: float = 25.0
    min_child_weight: float = 10.0
    colsample_bytree: float = 0.5
    subsample: float = 0.75
    n_estimators: int = 120
    n_seeds: int = 5          # seed bag: ~300 training nights make a single ensemble noisy
    threshold_rs_mwh: float = 15.0


def compute_live_eve_rtm(iex: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """RTM-DAM spreads per day from blocks delivered up to 22:45 IST (cleared before 23:20)."""
    d15 = iex["dam_15min"].select(["date", "block_idx", "hr", pl.col("mcp_rs_mwh").alias("d_mcp")])
    r15 = iex["rtm_15min"].select(["date", "block_idx", pl.col("mcp_rs_mwh").alias("r_mcp"), pl.col("is_cap").cast(pl.Float64).alias("r_cap")])
    return (
        d15.join(r15, on=["date", "block_idx"], how="inner")
        .filter(pl.col("hr") <= 22)
        .with_columns((pl.col("r_mcp") - pl.col("d_mcp")).alias("spd"))
        .group_by("date")
        .agg(
            pl.col("spd").mean().alias("rtm_day_spd_live"),
            pl.col("spd").filter(pl.col("hr").is_between(18, 22)).mean().alias("rtm_eve_spd_live"),
            pl.col("spd").filter(pl.col("hr").is_between(21, 22)).mean().alias("rtm_late_spd_live"),
            pl.col("r_cap").filter(pl.col("hr").is_between(18, 22)).mean().alias("rtm_eve_cap_live"),
        )
    )


def evening_features(iex: dict[str, pl.DataFrame], wx: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """One row per day p with every non-market feature known at 23:20 on p (column `p`)."""
    df_f, fcols, _ = build_feature_table(iex, wx, require_target=False)
    dam = (iex["dam_daily"].sort("date")
           .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("m"), (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("pv"))
           .with_columns((pl.col("pv").cum_sum().over("m") / pl.col("mcv_mwh").cum_sum().over("m")).alias("mtd_ddr"))
           .select("date", "mcp_rs_mwh", "mtd_ddr"))
    ev = (df_f.select(["date"] + fcols).rename({"date": "p"})
          .join(compute_live_eve_rtm(iex).rename({"date": "p"}), on="p", how="left")
          .join(dam.rename({"date": "p", "mcp_rs_mwh": "dam_p"}), on="p", how="inner")
          .with_columns((pl.col("p") + pl.duration(days=1)).alias("p1"))
          .join(dam.select(pl.col("date").alias("p1"), pl.col("mcp_rs_mwh").alias("dam_p1")), on="p1", how="inner"))
    return ev, fcols + RTM_COLS


def add_market_features(ev: pl.DataFrame) -> pl.DataFrame:
    """Needs columns p_close (mid at 23:20 on p), p_mid930 (mid at 09:30 on p), expiry, p_in_deliv, exit_day."""
    return ev.with_columns(
        (pl.col("dam_p1") - pl.col("dam_p")).alias("oj_ddam"),
        (pl.col("dam_p1") - pl.col("p_close")).alias("oj_dam_basis"),
        (pl.col("mtd_ddr") - pl.col("p_close")).alias("oj_mtd_basis"),
        (pl.col("p_close") - pl.col("p_mid930")).alias("oj_intraday"),
        (pl.col("expiry") - pl.col("p")).dt.total_days().cast(pl.Float64).alias("oj_dte"),
        pl.col("p_in_deliv").cast(pl.Float64).alias("oj_in_deliv"),
        (pl.col("exit_day") - pl.col("p")).dt.total_days().cast(pl.Float64).alias("oj_nights"),
    )


def build_oj_training_panel() -> tuple[pl.DataFrame, list[str]]:
    """Historical OJ nights (front contract): features, entry bid/ask at 23:20 on p, exit bid/ask at 09:30 on d, target y."""
    iex = load_iex_bundle(IEX_DIR)
    ev, cols = evening_features(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR))
    mcx = load_mcx_rank1_panel(TICK_DIR, entry_window=EXIT_WINDOW, close_window=ENTRY_WINDOW)
    nights = (mcx.sort(["ticker", "date"]).with_columns(
                  pl.col("date").shift(1).over("ticker").alias("p"),
                  pl.col("cb").shift(1).over("ticker").alias("p_cb"), pl.col("ca").shift(1).over("ticker").alias("p_ca"),
                  ((pl.col("b10") + pl.col("a10")) / 2).shift(1).over("ticker").alias("p_mid930"),
                  pl.col("in_deliv").shift(1).over("ticker").alias("p_in_deliv"))
              .filter(pl.col("p").is_not_null() & pl.col("p_cb").is_finite() & pl.col("b10").is_finite())
              .with_columns(((pl.col("p_cb") + pl.col("p_ca")) / 2).alias("p_close"),
                            ((pl.col("b10") + pl.col("a10")) / 2 - (pl.col("p_cb") + pl.col("p_ca")) / 2).alias("y")))
    panel = add_market_features(nights.join(ev, on="p", how="inner").with_columns(pl.col("date").alias("exit_day"))).sort("date")
    return panel, cols + MARKET_COLS


class OvernightJumpModel:
    """Seed-bagged regularised XGBoost point forecast of the overnight move (₹/MWh)."""

    name: str = "OvernightJumpXGB"

    def __init__(self, config: OvernightJumpConfig | None = None) -> None:
        self.config = config or OvernightJumpConfig()
        self.feature_cols_: list[str] = []
        self.boosters_: list[xgb.Booster] = []
        self.meta: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray, feature_cols: list[str], **meta) -> "OvernightJumpModel":
        c = self.config
        prm = {"objective": "reg:squarederror", "max_depth": c.max_depth, "eta": c.eta, "lambda": c.reg_lambda,
               "min_child_weight": c.min_child_weight, "colsample_bytree": c.colsample_bytree, "subsample": c.subsample,
               "verbosity": 0}
        self.boosters_ = [xgb.train({**prm, "seed": s}, xgb.DMatrix(X, label=y), num_boost_round=c.n_estimators)
                          for s in range(c.n_seeds)]
        self.feature_cols_ = list(feature_cols)
        self.meta = {"n_train": int(len(y)), "trained_at": dt.datetime.now().isoformat(timespec="seconds"), **meta}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.boosters_:
            raise RuntimeError("OvernightJumpModel must be fit or loaded before predict().")
        D = xgb.DMatrix(X)
        return np.mean([b.predict(D) for b in self.boosters_], axis=0).astype(np.float64)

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


# ---------------------------------------------------------------- month-aligned models

def month_model_path(month: dt.date) -> Path:
    return MODEL_ARTIFACT_DIR / f"oj_monthly_{month:%Y-%m}.pkl"


def train_month_model(panel: pl.DataFrame, cols: list[str], month: dt.date, min_train: int = 60) -> OvernightJumpModel | None:
    """Fit on nights whose exit day is before the 1st of `month` (None if fewer than min_train)."""
    tr = panel.filter(pl.col("date") < month)
    if tr.height < min_train:
        return None
    return OvernightJumpModel().fit(tr.select(cols).to_numpy().astype(float), tr["y"].to_numpy(), cols,
                                    month=f"{month:%Y-%m}", train_until=str(tr["date"].max()))


def backtest_month_models(panel: pl.DataFrame, months: list[dt.date], threshold: float | None = None) -> pl.DataFrame:
    """Score each month's nights with that month's saved model; one trade per night (1 lot, real bid/ask, fees)."""
    out = []
    for m in months:
        path = month_model_path(m)
        nxt = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        rows = panel.filter((pl.col("date") >= m) & (pl.col("date") < nxt))
        if not path.exists() or rows.is_empty():
            continue
        model = OvernightJumpModel.load(path)
        thr = threshold if threshold is not None else model.config.threshold_rs_mwh
        pred = model.predict(rows.select(model.feature_cols_).to_numpy().astype(float))
        side = np.where(np.abs(pred) >= thr, np.sign(pred), 0).astype(int)
        ent = np.where(side > 0, rows["p_ca"], rows["p_cb"]); ex = np.where(side > 0, rows["b10"], rows["a10"])
        fee = np.array([exact_rt_fee_rs(min(a, b), max(a, b)) for a, b in zip(ent, ex)])
        out.append(rows.select("p", "date", "y").with_columns(
            pl.Series("pred", pred), pl.Series("side", side), pl.Series("pnl", np.where(side != 0, side * (ex - ent) * 50 - fee, 0.0)),
            pl.lit(f"{m:%Y-%m}").alias("model_month")))
    return pl.concat(out) if out else pl.DataFrame()
