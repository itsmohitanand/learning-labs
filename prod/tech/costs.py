"""Exact MCX ELECDMBL transaction cost & fee calculator (single source of truth)."""

from __future__ import annotations

from prod.tech.config import CONTRACT, FEES, ContractSpec, FeeSchedule


def leg_fee_rs(
    price_rs_mwh: float,
    is_buy: bool,
    lots: int = 1,
    contract: ContractSpec = CONTRACT,
    fees: FeeSchedule = FEES,
) -> float:
    """Exact single-leg fee in INR for `lots` of ELECDMBL at `price_rs_mwh`."""
    turnover = float(price_rs_mwh) * contract.lot_mwh * lots
    brokerage = fees.brokerage_per_order_rs
    mcx_txn = turnover * fees.mcx_txn_rate
    sebi = turnover * fees.sebi_rate
    gst = fees.gst_rate * (brokerage + mcx_txn + sebi)
    statutory = turnover * (fees.stamp_buy_rate if is_buy else fees.ctt_sell_rate)
    return float(brokerage + mcx_txn + sebi + gst + statutory)


def exact_leg_fees_rs(
    entry_px: float,
    exit_px: float,
    side: int,
    lots: int = 1,
    contract: ContractSpec = CONTRACT,
    fees: FeeSchedule = FEES,
) -> tuple[float, float]:
    """Return `(entry_fee_rs, exit_fee_rs)` for `side` in {+1 (long), -1 (short)}."""
    if side not in (1, -1):
        raise ValueError(f"side must be +1 or -1, got {side}")
    entry_fee = leg_fee_rs(entry_px, is_buy=(side > 0), lots=lots, contract=contract, fees=fees)
    exit_fee = leg_fee_rs(exit_px, is_buy=(side < 0), lots=lots, contract=contract, fees=fees)
    return entry_fee, exit_fee


def exact_rt_fee_rs(
    buy_px: float,
    sell_px: float,
    lots: int = 1,
    contract: ContractSpec = CONTRACT,
    fees: FeeSchedule = FEES,
) -> float:
    """Exact round-trip INR fee given buy and sell execution prices."""
    return (
        leg_fee_rs(buy_px, is_buy=True, lots=lots, contract=contract, fees=fees)
        + leg_fee_rs(sell_px, is_buy=False, lots=lots, contract=contract, fees=fees)
    )
