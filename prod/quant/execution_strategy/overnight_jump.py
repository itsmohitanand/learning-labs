"""OvernightJump Paper Strategy (`23:20 IST -> 10:00 IST`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OvernightJumpStrategyConfig:
    """Configuration for the OvernightJump paper-trading strategy."""

    strategy_id: str = "ELECDMBL_OvernightJump_Paper"
    lots: int = 1
    threshold_rs_mwh: float = 20.0


@dataclass(frozen=True)
class OvernightJumpDecision:
    side: int  # +1 long, -1 short, 0 flat
    pred_rs_mwh: float
    reason: str


class OvernightJumpStrategy:
    """Stateless evaluator for OvernightJumpXGB (`abs(pred) >= 20`)."""

    def __init__(self, config: OvernightJumpStrategyConfig | None = None) -> None:
        self.config = config or OvernightJumpStrategyConfig()

    def evaluate(self, pred_rs_mwh: float, *, is_flat: bool = True) -> OvernightJumpDecision:
        if not is_flat:
            return OvernightJumpDecision(0, pred_rs_mwh, "paper position already open")
        if not np.isfinite(pred_rs_mwh):
            return OvernightJumpDecision(0, 0.0, "non-finite prediction")
        thr = self.config.threshold_rs_mwh
        if abs(pred_rs_mwh) >= thr:
            side = 1 if pred_rs_mwh > 0 else -1
            lbl = "LONG" if side > 0 else "SHORT"
            return OvernightJumpDecision(side, float(pred_rs_mwh), f"PAPER {lbl} (|{pred_rs_mwh:.1f}| >= {thr:.0f})")
        return OvernightJumpDecision(0, float(pred_rs_mwh), f"NO TRADE (|{pred_rs_mwh:.1f}| < {thr:.0f})")
