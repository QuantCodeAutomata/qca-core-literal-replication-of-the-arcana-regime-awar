"""
test_cost_model.py
==================
Tests for the transaction cost model.
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.cost_model import (
    get_cost_rate,
    compute_leg_transaction_cost,
    compute_pair_transaction_costs,
    compute_portfolio_transaction_costs,
    LIQUID_COST_BPS,
    ILLIQUID_COST_BPS,
    BPS_TO_DECIMAL,
)


# ─── Tests: Cost Rate ─────────────────────────────────────────────────────────

def test_get_cost_rate_liquid():
    """Test liquid ticker gets 5 bps cost."""
    liquidity_map = {"AAPL": "liquid"}
    rate = get_cost_rate("AAPL", liquidity_map)
    assert abs(rate - 5 * BPS_TO_DECIMAL) < 1e-10


def test_get_cost_rate_illiquid():
    """Test illiquid ticker gets 15 bps cost."""
    liquidity_map = {"XYZ": "illiquid"}
    rate = get_cost_rate("XYZ", liquidity_map)
    assert abs(rate - 15 * BPS_TO_DECIMAL) < 1e-10


def test_get_cost_rate_default_liquid():
    """Test unknown ticker defaults to liquid."""
    liquidity_map = {}
    rate = get_cost_rate("UNKNOWN", liquidity_map)
    assert abs(rate - 5 * BPS_TO_DECIMAL) < 1e-10


def test_get_cost_rate_custom_bps():
    """Test custom bps values."""
    liquidity_map = {"A": "liquid", "B": "illiquid"}
    rate_a = get_cost_rate("A", liquidity_map, liquid_cost_bps=10, illiquid_cost_bps=20)
    rate_b = get_cost_rate("B", liquidity_map, liquid_cost_bps=10, illiquid_cost_bps=20)
    assert abs(rate_a - 10 * BPS_TO_DECIMAL) < 1e-10
    assert abs(rate_b - 20 * BPS_TO_DECIMAL) < 1e-10


# ─── Tests: Leg Transaction Cost ──────────────────────────────────────────────

def test_compute_leg_tc_formula():
    """Test leg TC = |delta_weight| * cost_rate."""
    weight_change = 0.10
    cost_rate = 5 * BPS_TO_DECIMAL
    tc = compute_leg_transaction_cost(weight_change, cost_rate)
    expected = 0.10 * 5 * BPS_TO_DECIMAL
    assert abs(tc - expected) < 1e-10


def test_compute_leg_tc_absolute_value():
    """Test leg TC uses absolute value of weight change."""
    cost_rate = 5 * BPS_TO_DECIMAL
    tc_pos = compute_leg_transaction_cost(0.10, cost_rate)
    tc_neg = compute_leg_transaction_cost(-0.10, cost_rate)
    assert abs(tc_pos - tc_neg) < 1e-10


def test_compute_leg_tc_zero_change():
    """Test zero weight change gives zero TC."""
    tc = compute_leg_transaction_cost(0.0, 5 * BPS_TO_DECIMAL)
    assert tc == 0.0


def test_compute_leg_tc_non_negative():
    """Test TC is always non-negative."""
    for delta in [-0.5, -0.1, 0.0, 0.1, 0.5]:
        tc = compute_leg_transaction_cost(delta, 5 * BPS_TO_DECIMAL)
        assert tc >= 0


# ─── Tests: Pair Transaction Costs ────────────────────────────────────────────

def test_compute_pair_tc_opening_position():
    """Test TC for opening a new pair position."""
    liquidity_map = {"AAPL": "liquid", "MSFT": "liquid"}
    tc = compute_pair_transaction_costs(
        weight_a_prev=0.0, weight_a_curr=0.10,
        weight_b_prev=0.0, weight_b_curr=-0.10,
        ticker_a="AAPL", ticker_b="MSFT",
        liquidity_map=liquidity_map,
    )
    # TC = 0.10 * 5bps + 0.10 * 5bps = 0.001
    expected = 2 * 0.10 * 5 * BPS_TO_DECIMAL
    assert abs(tc - expected) < 1e-10


def test_compute_pair_tc_closing_position():
    """Test TC for closing a pair position."""
    liquidity_map = {"AAPL": "liquid", "MSFT": "liquid"}
    tc = compute_pair_transaction_costs(
        weight_a_prev=0.10, weight_a_curr=0.0,
        weight_b_prev=-0.10, weight_b_curr=0.0,
        ticker_a="AAPL", ticker_b="MSFT",
        liquidity_map=liquidity_map,
    )
    expected = 2 * 0.10 * 5 * BPS_TO_DECIMAL
    assert abs(tc - expected) < 1e-10


def test_compute_pair_tc_no_change():
    """Test zero TC when weights don't change."""
    liquidity_map = {"AAPL": "liquid", "MSFT": "liquid"}
    tc = compute_pair_transaction_costs(
        weight_a_prev=0.10, weight_a_curr=0.10,
        weight_b_prev=-0.10, weight_b_curr=-0.10,
        ticker_a="AAPL", ticker_b="MSFT",
        liquidity_map=liquidity_map,
    )
    assert tc == 0.0


# ─── Tests: Portfolio Transaction Costs ───────────────────────────────────────

def test_compute_portfolio_tc_basic():
    """Test portfolio TC computation."""
    liquidity_map = {"A": "liquid", "B": "liquid", "C": "liquid"}
    prev_weights = {"A": 0.0, "B": 0.0}
    curr_weights = {"A": 0.10, "B": -0.10}

    tc = compute_portfolio_transaction_costs(prev_weights, curr_weights, liquidity_map)
    expected = 2 * 0.10 * 5 * BPS_TO_DECIMAL
    assert abs(tc - expected) < 1e-10


def test_compute_portfolio_tc_no_change():
    """Test zero TC when no weights change."""
    liquidity_map = {"A": "liquid", "B": "liquid"}
    weights = {"A": 0.10, "B": -0.10}

    tc = compute_portfolio_transaction_costs(weights, weights, liquidity_map)
    assert tc == 0.0


def test_compute_portfolio_tc_non_negative():
    """Test portfolio TC is always non-negative."""
    liquidity_map = {"A": "liquid", "B": "illiquid"}
    prev = {"A": 0.10, "B": -0.05}
    curr = {"A": -0.05, "B": 0.10}

    tc = compute_portfolio_transaction_costs(prev, curr, liquidity_map)
    assert tc >= 0


def test_compute_portfolio_tc_new_ticker():
    """Test TC for ticker appearing in curr but not prev."""
    liquidity_map = {"A": "liquid", "B": "liquid"}
    prev = {}
    curr = {"A": 0.10, "B": -0.10}

    tc = compute_portfolio_transaction_costs(prev, curr, liquidity_map)
    expected = 2 * 0.10 * 5 * BPS_TO_DECIMAL
    assert abs(tc - expected) < 1e-10


def test_compute_portfolio_tc_removed_ticker():
    """Test TC for ticker in prev but not curr (position closed)."""
    liquidity_map = {"A": "liquid", "B": "liquid"}
    prev = {"A": 0.10, "B": -0.10}
    curr = {}

    tc = compute_portfolio_transaction_costs(prev, curr, liquidity_map)
    expected = 2 * 0.10 * 5 * BPS_TO_DECIMAL
    assert abs(tc - expected) < 1e-10


# ─── Tests: Mathematical Properties ──────────────────────────────────────────

def test_tc_proportional_to_turnover():
    """Test TC is proportional to turnover."""
    liquidity_map = {"A": "liquid"}
    tc1 = compute_portfolio_transaction_costs({"A": 0.0}, {"A": 0.10}, liquidity_map)
    tc2 = compute_portfolio_transaction_costs({"A": 0.0}, {"A": 0.20}, liquidity_map)
    assert abs(tc2 / tc1 - 2.0) < 1e-10


def test_tc_illiquid_higher_than_liquid():
    """Test illiquid names have higher TC than liquid."""
    liq_map = {"A": "liquid", "B": "illiquid"}
    tc_liq = compute_portfolio_transaction_costs({"A": 0.0}, {"A": 0.10}, liq_map)
    tc_illiq = compute_portfolio_transaction_costs({"B": 0.0}, {"B": 0.10}, liq_map)
    assert tc_illiq > tc_liq
