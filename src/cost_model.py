"""
cost_model.py
=============
Transaction cost model for the ARCANA pairs strategy.

Applies per-side basis point costs on every absolute change in leg weight.
Liquid names: 5 bps per side.
Illiquid names: 15 bps per side.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Cost constants
LIQUID_COST_BPS = 5
ILLIQUID_COST_BPS = 15
BPS_TO_DECIMAL = 1e-4


def get_cost_rate(
    ticker: str,
    liquidity_map: dict[str, str],
    liquid_cost_bps: int = LIQUID_COST_BPS,
    illiquid_cost_bps: int = ILLIQUID_COST_BPS,
) -> float:
    """
    Get the per-side transaction cost rate for a ticker.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    liquidity_map : dict
        Ticker -> 'liquid' or 'illiquid'.
    liquid_cost_bps : int
        Cost for liquid names in basis points.
    illiquid_cost_bps : int
        Cost for illiquid names in basis points.

    Returns
    -------
    float
        Per-side cost rate as a decimal (e.g., 0.0005 for 5 bps).
    """
    bucket = liquidity_map.get(ticker, "liquid")
    if bucket == "liquid":
        return liquid_cost_bps * BPS_TO_DECIMAL
    else:
        return illiquid_cost_bps * BPS_TO_DECIMAL


def compute_leg_transaction_cost(
    weight_change: float,
    cost_rate: float,
) -> float:
    """
    Compute transaction cost for a single leg weight change.

    Cost = |delta_weight| * cost_rate (per side, applied once per trade).

    Parameters
    ----------
    weight_change : float
        Absolute change in leg weight.
    cost_rate : float
        Per-side cost rate as decimal.

    Returns
    -------
    float
        Transaction cost as fraction of portfolio value.
    """
    return abs(weight_change) * cost_rate


def compute_pair_transaction_costs(
    weight_a_prev: float,
    weight_a_curr: float,
    weight_b_prev: float,
    weight_b_curr: float,
    ticker_a: str,
    ticker_b: str,
    liquidity_map: dict[str, str],
    liquid_cost_bps: int = LIQUID_COST_BPS,
    illiquid_cost_bps: int = ILLIQUID_COST_BPS,
) -> float:
    """
    Compute total transaction cost for a pair position change.

    Parameters
    ----------
    weight_a_prev : float
        Previous weight of leg A.
    weight_a_curr : float
        Current target weight of leg A.
    weight_b_prev : float
        Previous weight of leg B.
    weight_b_curr : float
        Current target weight of leg B.
    ticker_a : str
        Ticker of leg A.
    ticker_b : str
        Ticker of leg B.
    liquidity_map : dict
        Ticker -> liquidity bucket.
    liquid_cost_bps : int
        Liquid cost in bps.
    illiquid_cost_bps : int
        Illiquid cost in bps.

    Returns
    -------
    float
        Total transaction cost as fraction of portfolio value.
    """
    cost_a = get_cost_rate(ticker_a, liquidity_map, liquid_cost_bps, illiquid_cost_bps)
    cost_b = get_cost_rate(ticker_b, liquidity_map, liquid_cost_bps, illiquid_cost_bps)

    tc_a = compute_leg_transaction_cost(weight_a_curr - weight_a_prev, cost_a)
    tc_b = compute_leg_transaction_cost(weight_b_curr - weight_b_prev, cost_b)

    return tc_a + tc_b


def compute_portfolio_transaction_costs(
    prev_weights: dict[str, float],
    curr_weights: dict[str, float],
    liquidity_map: dict[str, str],
    liquid_cost_bps: int = LIQUID_COST_BPS,
    illiquid_cost_bps: int = ILLIQUID_COST_BPS,
) -> float:
    """
    Compute total portfolio transaction costs from weight changes.

    Parameters
    ----------
    prev_weights : dict
        Previous ticker -> weight.
    curr_weights : dict
        Current target ticker -> weight.
    liquidity_map : dict
        Ticker -> liquidity bucket.
    liquid_cost_bps : int
        Liquid cost in bps.
    illiquid_cost_bps : int
        Illiquid cost in bps.

    Returns
    -------
    float
        Total transaction cost as fraction of portfolio value.
    """
    all_tickers = set(prev_weights.keys()) | set(curr_weights.keys())
    total_cost = 0.0

    for ticker in all_tickers:
        prev_w = prev_weights.get(ticker, 0.0)
        curr_w = curr_weights.get(ticker, 0.0)
        delta_w = abs(curr_w - prev_w)
        if delta_w > 1e-10:
            cost_rate = get_cost_rate(ticker, liquidity_map, liquid_cost_bps, illiquid_cost_bps)
            total_cost += delta_w * cost_rate

    return total_cost
