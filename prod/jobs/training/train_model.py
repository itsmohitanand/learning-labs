"""Training Job 3: Run expanding 3m walk-forward validation, MCX backtest & save latest.pkl.

Usage:
  uv run python -m prod.jobs.training.train_model --save-model
  uv run python -m prod.jobs.training.train_model --use-cached-s1 --save-model
"""

from prod.quant.train_and_eval import main

if __name__ == "__main__":
    raise SystemExit(main())
