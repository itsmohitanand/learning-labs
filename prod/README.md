# `prod/` — Production Trading System (`ELECDMBL` / `MorningPulse`)

Clean, modular, **zero-`pandas`** production package (Polars + NumPy + JAX + XGBoost + SciPy) split into **`quant/`** (modeling, validation, strategy, backtest) and **`tech/`** (config, data feeds, exact fees, risk guards, execution, daily runner).

## Strategy & Model Naming
- **Winning Strategy:** **`MorningPulse`** (`ELECDMBL_MorningPulse_v1`) — pre-`10:00 IST` Rank 1 delivery-month `ELECDMBL` trade exploiting morning `RTM(t, 00:00–09:00 IST)` surprise + weather forecasts before the `11:30–11:50 IST` DAM auction rush and overnight drift.
  - Primary 1-parameter rule: enter 1 lot (`50 MWh`) in `sign(μ)` when **`|μ| · P(win) ≥ 190`**, flat, and inside delivery month; exit `Close(t+1)` (or exact DDR if expiry day) on the exact same contract.
- **Primary Model (`latest.pkl`):** **`DeltaDAM_RawCFM_v1`** (`1 XGB + 10 MLPs + 10 Student-t Residual CFMs = 20 NNs`, `1,280` samples/day, `refit_full=False`).
  - Also evaluated side-by-side in `walkforward.py`: **`DeltaDAM_RankGaussCFM_v1`** (`RankGaussTransform` $\Phi^{-1}(F_{\text{tr}}(y)) \cdot \sigma_{\text{tr}}$). **`Raw` wins** on `CRPS` (`₹226.6` vs `₹228.4`), `R²` (`+0.671` vs `+0.665`), `2026 res_R²` (`+0.438` vs `+0.435`), and `PIT` uniformity (`p=0.500` vs `0.279`).
  - *Why `RankGaussTransform` vs uniform `Quantile[1..1000]`?* Uniform `[1..1000]` squashes tail spacing (`R²` drops to `+0.598`, `CRPS` worsens to `₹247.9`); Rank-Gauss stretches ranks through $\Phi^{-1}$ to preserve smooth Gaussian tails while bounding extreme outliers.

## Package Layout
```text
prod/
├── datasets/                  # Dataset construction, validation & atomic parquet caching
│   └── builder.py             # build_and_save_training_dataset, build_live_feature_row, build_and_save_mcx_panel
├── jobs/
│   ├── crontab.example        # Mon-Fri 10:00/12:00/14:00 IST + quarterly offline retrain
│   ├── training/              # Offline/quarterly data download, dataset build & model training
│   │   ├── download_training_data.py
│   │   ├── build_training_dataset.py
│   │   └── train_model.py
│   └── local/                 # Small fast daily scheduled jobs (IST)
│       ├── job_1000_morning_entry.py   # 10:00 IST: MorningPulse signal + RiskGuard + execution
│       ├── job_1200_auction_check.py   # 12:00 IST: auction-close >₹10/MWh adverse-flow scratch check
│       └── job_1400_dam_refresh.py     # 14:00 IST: refresh DAM, score blind forecast, info S1 drift
├── quant/
│   ├── models/                # Reusable building blocks for ANY strategy
│   │   ├── base.py            # PointModel, DistributionModel, TargetTransform, PredictionDistribution
│   │   ├── transforms.py      # IdentityTransform, WinsorizeTransform, RankGaussTransform
│   │   ├── ridge.py           # JaxEWRidgeModel
│   │   ├── xgb.py             # RegularizedXGBModel
│   │   ├── mlp.py             # JaxMLPRegressor (LayerNorm + SiLU + skip, N-seed ensemble)
│   │   └── cfm.py             # JaxResidualCFM (Student-t / Gaussian base noise, Heun ODE)
│   ├── features.py            # Exact 53-feature builder (strictly <= 09:00 IST, fail-closed live check)
│   ├── composite.py           # DeltaDAMModel (composes Stage 1 + Stage 2B branches, save/load)
│   ├── walkforward.py         # Separate calendar-aligned walk-forward (weekly / monthly / quarterly)
│   ├── validation.py          # Proper scoring (CRPS, NLL, Brier, PIT KS, DM HAC) + Mon-Fri metrics
│   ├── strategy.py            # MorningPulseConfig & MorningPulseStrategy
│   ├── backtest.py            # Real L1 Bid/Ask MCX backtester, exact fees, daily-MTM, Expiry->DDR
│   └── train_and_eval.py      # Simple end-to-end CLI: walk-forward train, validate, backtest & save
└── tech/
    ├── config.py              # Paths, ELECDMBL contract specs, fee schedule, risk limits
    ├── costs.py               # Exact statutory + brokerage fee calculator (single source of truth)
    ├── data_feeds.py          # IEX / PSP-weighted weather / MCX L1 loaders + readiness checks
    ├── execution.py           # OrderIntent, Fill, PositionLedger, RiskGuard, Paper & Broker adapters
    └── runner.py              # Daily live/paper cycle (weekday/RTM/weather fail-closed + v2 advisory)
```

## What to Run in Prod

### 1. Offline Training Pipeline (Quarterly or Weekly Retrain)
```bash
# Step 1: Refresh IEX (DAM/RTM/GDAM) & Open-Meteo previous-runs forecasts
uv run python -m prod.jobs.training.download_training_data --only all

# Step 2: Build & validate cached 53-feature training parquet (+ MCX Rank 1 panel)
uv run python -m prod.jobs.training.build_training_dataset --with-mcx

# Step 3: Walk-forward train, validate, backtest & save data/models/morning_pulse/latest.pkl
#   --freq: quarterly (default), monthly, or weekly (ISO calendar weeks Mon->Sun)
#   Note: refit_full=False (early-stopped 85/15 checkpoint avoids overfitting recent regime)
uv run python -m prod.jobs.training.train_model --freq quarterly --save-model
```

### 2. Daily Local Jobs (Mon–Fri, IST — see `prod/jobs/crontab.example`)
```bash
# 10:00 IST — MorningPulse entry signal (pass live Rank 1 ticker; auto-checks delivery month & open position)
uv run python -m prod.jobs.local.job_1000_morning_entry --ticker ELECDMBL30DEC26FUT --dry-run

# 12:00 IST — Optional auction-close adverse-flow check (> ₹10/MWh against position)
uv run python -m prod.jobs.local.job_1200_auction_check

# 14:00 IST — Refresh printed DAM/RTM/GDAM, score yesterday's blind forecast, log info S1 drift
uv run python -m prod.jobs.local.job_1400_dam_refresh --fetch
```

## Reusing Individual Models in Another Strategy
```python
from prod.quant.models import RegularizedXGBModel, JaxMLPRegressor, JaxResidualCFM, RankGaussTransform

tf = RankGaussTransform().fit(y_tr)
xgb = RegularizedXGBModel().fit(X_tr, tf.forward(y_tr), sample_weight=w)
mlp = JaxMLPRegressor(n_ens=10).fit(X_tr, tf.forward(y_tr), sample_weight=w)
cfm = JaxResidualCFM(n_ens=10, heavy_df=5.0).fit(Z_tr, resid_tr, sample_weight=w)
```
