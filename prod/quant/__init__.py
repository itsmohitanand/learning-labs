"""Quant layer: modular models, DeltaDAMModel, features, validation, MorningPulse strategy & backtest."""

from prod.quant.composite import DeltaDAMConfig, DeltaDAMModel
from prod.quant.strategy import MorningPulseConfig, MorningPulseStrategy, SignalDecision

__all__ = [
    "DeltaDAMConfig",
    "DeltaDAMModel",
    "MorningPulseConfig",
    "MorningPulseStrategy",
    "SignalDecision",
]
