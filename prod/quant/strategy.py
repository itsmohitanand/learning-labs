"""Winning Strategy: MorningPulse (`ELECDMBL_MorningPulse_v1`).

Exploits pre-10:00 IST predictability of tomorrow's stationary IEX ΔDAM using
cleared morning RTM(t, 00:00-09:00 IST), congestion, and zero-lookahead weather
forecasts via DeltaDAMModel (50/50 Raw + Rank-Gauss PIT-CFM Mixture).

Primary production entry rule (1 parameter, smooth plateau):
  Enter 1 lot (50 MWh) at 10:00 IST in sign(μ) if:
    - Contract is Rank 1 AND inside its delivery month (date < expiry)
    - Currently flat (strictly non-overlapping 1-day hold)
    - |μ| * P(win) >= 190   (or alternative mode: 'sqrt_sigma' / 'p_floor')
  Exit at Close(t+1) on the EXACT same contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

RuleMode = Literal["mu_times_p", "sqrt_sigma", "p_floor", "snr_floor"]


@dataclass(frozen=True)
class MorningPulseConfig:
    """Configuration for the MorningPulse execution rule."""

    strategy_id: str = "ELECDMBL_MorningPulse_v1"
    lots: int = 1
    rule_mode: RuleMode = "mu_times_p"
    threshold: float = 190.0          # |μ| * P(win) >= 190 (default 1-param champion)
    min_abs_mu: float = 250.0         # used only by 'p_floor' and 'snr_floor'


@dataclass(frozen=True)
class SignalDecision:
    side: int  # +1 long, -1 short, 0 flat
    score: float
    reason: str


class MorningPulseStrategy:
    """Stateless per-day signal evaluator for the MorningPulse strategy."""

    def __init__(self, config: MorningPulseConfig | None = None) -> None:
        self.config = config or MorningPulseConfig()

    def evaluate_day(
        self,
        *,
        mu: float,
        sd: float,
        p_win: float,
        in_delivery_month: bool,
        is_flat: bool,
    ) -> SignalDecision:
        if not in_delivery_month:
            return SignalDecision(0, 0.0, "outside delivery month")
        if not is_flat:
            return SignalDecision(0, 0.0, "position already open")
        if not (np.isfinite(mu) and np.isfinite(sd) and np.isfinite(p_win)):
            return SignalDecision(0, 0.0, "non-finite forecast")

        mode = self.config.rule_mode
        thr = self.config.threshold
        direction = 1 if mu > 0 else (-1 if mu < 0 else 0)
        if direction == 0:
            return SignalDecision(0, 0.0, "zero expected move")

        if mode == "mu_times_p":
            score = abs(mu) * p_win
            ok = score >= thr
            lbl = f"|μ|·P={score:.1f} vs {thr:.1f}"
        elif mode == "sqrt_sigma":
            score = abs(mu) / np.sqrt(max(sd, 1e-6))
            ok = score >= thr
            lbl = f"|μ|/√σ={score:.2f} vs {thr:.2f}"
        elif mode == "p_floor":
            score = p_win
            ok = (p_win >= thr) and (abs(mu) >= self.config.min_abs_mu)
            lbl = f"P={p_win:.3f}>={thr:.2f}, |μ|={abs(mu):.0f}>={self.config.min_abs_mu:.0f}"
        elif mode == "snr_floor":
            score = abs(mu) / (sd + 1e-6)
            ok = (score >= thr) and (abs(mu) >= self.config.min_abs_mu)
            lbl = f"|μ/σ|={score:.2f}>={thr:.2f}, |μ|={abs(mu):.0f}>={self.config.min_abs_mu:.0f}"
        else:
            raise ValueError(f"Unknown rule_mode: {mode!r}")

        if ok:
            return SignalDecision(direction, float(score), f"ENTRY {'LONG' if direction > 0 else 'SHORT'} ({lbl})")
        return SignalDecision(0, float(score), f"NO TRADE ({lbl})")
