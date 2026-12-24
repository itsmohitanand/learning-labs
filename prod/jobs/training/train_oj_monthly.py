"""Train month-aligned OvernightJump models and backtest them from the saved files.

  uv run python -m prod.jobs.training.train_oj_monthly                       # this month's model
  uv run python -m prod.jobs.training.train_oj_monthly --from 2025-11        # every month from 2025-11 to now
  uv run python -m prod.jobs.training.train_oj_monthly --from 2025-11 --backtest
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import polars as pl

from prod.quant.models.overnight_jump import backtest_month_models, build_oj_training_panel, month_model_path, train_month_model


def main() -> int:
    ap = argparse.ArgumentParser(description="Month-aligned OvernightJump models")
    ap.add_argument("--from", dest="start", help="first month YYYY-MM (default: this month only)")
    ap.add_argument("--backtest", action="store_true", help="score each month with its saved model and print the P&L")
    args = ap.parse_args()

    today = dt.date.today().replace(day=1)
    m = dt.date.fromisoformat(f"{args.start}-01") if args.start else today
    months = []
    while m <= today:
        months.append(m)
        m = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)

    panel, cols = build_oj_training_panel()
    print(f"OJ panel: {panel.height} nights {panel['date'].min()} -> {panel['date'].max()}, {len(cols)} features")
    for m in months:
        model = train_month_model(panel, cols, m)
        if model is None:
            print(f"{m:%Y-%m}: too few nights before this month, skipped")
            continue
        model.save(month_model_path(m))
        print(f"{m:%Y-%m}: trained on {model.meta['n_train']} nights to {model.meta['train_until']} -> {month_model_path(m).name}")

    if args.backtest:
        T = backtest_month_models(panel, months)
        tr = T.filter(pl.col("side") != 0)
        ic = np.corrcoef(T["pred"], T["y"])[0, 1]
        by = tr.group_by("model_month").agg(pl.len().alias("trades"), pl.col("pnl").sum().round(0).alias("pnl"),
                                            (pl.col("pnl") > 0).mean().round(2).alias("win")).sort("model_month")
        eq = tr.sort("date")["pnl"].cum_sum()
        print(f"\nBacktest from saved monthly models: {T.height} nights, corr(pred, move) {ic:+.3f}")
        print(f"{tr.height} trades, net ₹{tr['pnl'].sum():,.0f}, win {(tr['pnl'] > 0).mean() * 100:.1f}%, "
              f"max drawdown ₹{float((eq - eq.cum_max()).min()):,.0f}")
        with pl.Config(tbl_rows=40):
            print(by)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
