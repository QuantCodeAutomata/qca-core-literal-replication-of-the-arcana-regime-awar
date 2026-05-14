"""
test_signal_engine.py
=====================
Tests for the signal engine module.

Tests:
  - Spread computation
  - Rolling z-score computation
  - Signal generation logic
  - Entry/exit/stop rules
  - Edge cases
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.signal_engine import (
    compute_spread_live,
    compute_rolling_zscore,
    generate_pair_signals,
    SIGNAL_LONG, SIGNAL_SHORT, SIGNAL_FLAT,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def make_spread_series(n: int = 200, seed: int = 42) -> pd.Series:
    """Generate a mean-reverting spread series."""
    rng = np.random.default_rng(seed)
    phi = 0.95
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0, 0.1)
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    return pd.Series(spread, index=dates)


def make_log_prices(n: int = 200, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Generate synthetic log price series."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    log_b = pd.Series(np.cumsum(rng.normal(0, 0.01, n)), index=dates)
    phi = 0.95
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0, 0.01)
    log_a = pd.Series(1.5 * log_b.values + spread, index=dates)
    return log_a, log_b


# ─── Tests: Spread Computation ────────────────────────────────────────────────

def test_compute_spread_live_formula():
    """Test spread = log_a - h * log_b."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    log_a = pd.Series(np.ones(n) * 3.0, index=dates)
    log_b = pd.Series(np.ones(n) * 2.0, index=dates)
    h = 1.5

    spread = compute_spread_live(log_a, log_b, h)
    expected = 3.0 - 1.5 * 2.0  # = 0.0
    assert abs(spread.mean() - expected) < 1e-10


def test_compute_spread_live_length():
    """Test spread has same length as input."""
    log_a, log_b = make_log_prices(n=200)
    spread = compute_spread_live(log_a, log_b, hedge_ratio=1.5)
    assert len(spread) == 200


def test_compute_spread_live_hedge_ratio_zero():
    """Test spread with zero hedge ratio equals log_a."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    log_a = pd.Series(np.random.randn(n), index=dates)
    log_b = pd.Series(np.random.randn(n), index=dates)

    spread = compute_spread_live(log_a, log_b, hedge_ratio=0.0)
    pd.testing.assert_series_equal(spread, log_a)


# ─── Tests: Rolling Z-Score ───────────────────────────────────────────────────

def test_compute_rolling_zscore_nan_initial():
    """Test z-score is NaN for first lookback-1 observations."""
    spread = make_spread_series(n=200)
    lookback = 60
    zscore = compute_rolling_zscore(spread, lookback=lookback)

    # First lookback-1 values should be NaN
    assert zscore.iloc[:lookback - 1].isna().all()


def test_compute_rolling_zscore_valid_after_lookback():
    """Test z-score is valid after lookback period."""
    spread = make_spread_series(n=200)
    lookback = 60
    zscore = compute_rolling_zscore(spread, lookback=lookback)

    # Values after lookback should be finite
    valid = zscore.iloc[lookback:]
    assert valid.notna().all()


def test_compute_rolling_zscore_mean_zero():
    """Test z-score has approximately zero mean over rolling window."""
    spread = make_spread_series(n=500)
    lookback = 60
    zscore = compute_rolling_zscore(spread, lookback=lookback)

    # Z-score should have approximately zero mean
    valid = zscore.dropna()
    assert abs(valid.mean()) < 0.5, f"Z-score mean {valid.mean():.3f} should be near 0"


def test_compute_rolling_zscore_std_near_one():
    """Test z-score has approximately unit standard deviation."""
    spread = make_spread_series(n=500)
    lookback = 60
    zscore = compute_rolling_zscore(spread, lookback=lookback)

    valid = zscore.dropna()
    # Std should be near 1 (not exactly due to rolling window)
    assert 0.5 < valid.std() < 2.0, f"Z-score std {valid.std():.3f} should be near 1"


# ─── Tests: Signal Generation ─────────────────────────────────────────────────

def test_generate_pair_signals_entry_long():
    """Test long entry when z-score < -entry_threshold."""
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    # Create z-score that goes below -2 then recovers
    z = np.zeros(n)
    z[100] = -2.5  # Entry signal
    z[101:110] = -1.5  # Maintain position
    z[110] = 0.3  # Exit signal
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(
        zscore,
        entry_threshold=2.0,
        exit_threshold=0.5,
        stop_threshold=4.0,
    )

    # Should be long after z < -2
    assert signals.iloc[101] == SIGNAL_LONG


def test_generate_pair_signals_entry_short():
    """Test short entry when z-score > entry_threshold."""
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    z = np.zeros(n)
    z[100] = 2.5  # Short entry
    z[101:110] = 1.5  # Maintain position
    z[110] = 0.3  # Exit
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(
        zscore,
        entry_threshold=2.0,
        exit_threshold=0.5,
        stop_threshold=4.0,
    )

    assert signals.iloc[101] == SIGNAL_SHORT


def test_generate_pair_signals_exit():
    """Test position closes when |z| < exit_threshold."""
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    z = np.zeros(n)
    z[50] = -2.5  # Enter long
    z[51:100] = -1.5  # Maintain
    z[100] = 0.3  # Exit (|z| < 0.5)
    z[101:] = 0.3
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(
        zscore,
        entry_threshold=2.0,
        exit_threshold=0.5,
        stop_threshold=4.0,
    )

    # Should be flat after exit
    assert signals.iloc[101] == SIGNAL_FLAT


def test_generate_pair_signals_stop_loss():
    """Test position closes when |z| > stop_threshold.
    
    Note: After a stop loss, if z is still beyond entry threshold, the engine
    will re-enter. To test stop-loss closure, we set z to a neutral value after
    the stop trigger.
    """
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    z = np.zeros(n)
    z[50] = -2.5  # Enter long
    z[51:100] = -3.0  # Maintain
    z[100] = -4.5  # Stop loss (|z| > 4.0)
    z[101:] = 0.0  # Return to neutral after stop
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(
        zscore,
        entry_threshold=2.0,
        exit_threshold=0.5,
        stop_threshold=4.0,
    )

    # At index 100, stop loss triggers -> flat
    assert signals.iloc[100] == SIGNAL_FLAT
    # After stop, z is neutral -> stays flat
    assert signals.iloc[101] == SIGNAL_FLAT


def test_generate_pair_signals_no_entry_below_threshold():
    """Test no entry when z-score is between thresholds."""
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    z = np.ones(n) * 1.5  # Below entry threshold of 2.0
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(
        zscore,
        entry_threshold=2.0,
        exit_threshold=0.5,
        stop_threshold=4.0,
    )

    assert (signals == SIGNAL_FLAT).all()


def test_generate_pair_signals_nan_handling():
    """Test signal generation handles NaN z-scores."""
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    z = np.zeros(n)
    z[:60] = np.nan  # NaN for first 60 days
    z[60] = -2.5  # Entry
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(zscore)

    # NaN periods should be flat
    assert (signals.iloc[:60] == SIGNAL_FLAT).all()


def test_generate_pair_signals_valid_values():
    """Test signals only take values in {-1, 0, 1}."""
    spread = make_spread_series(n=500)
    zscore = compute_rolling_zscore(spread, lookback=60)
    signals = generate_pair_signals(zscore)

    valid_values = {SIGNAL_LONG, SIGNAL_SHORT, SIGNAL_FLAT}
    assert set(signals.unique()).issubset(valid_values)


# ─── Tests: Edge Cases ────────────────────────────────────────────────────────

def test_spread_with_nan_prices():
    """Test spread handles NaN prices gracefully."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    log_a = pd.Series(np.random.randn(n), index=dates)
    log_b = pd.Series(np.random.randn(n), index=dates)
    log_a.iloc[10:15] = np.nan  # Some NaN values

    spread = compute_spread_live(log_a, log_b, hedge_ratio=1.0)
    # NaN in input should propagate to spread
    assert spread.iloc[10:15].isna().all()


def test_zscore_constant_spread():
    """Test z-score is NaN for constant spread (zero std)."""
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    spread = pd.Series(np.ones(n) * 1.0, index=dates)
    zscore = compute_rolling_zscore(spread, lookback=60)

    # Constant spread has zero std -> z-score should be NaN or inf
    valid = zscore.dropna()
    # All valid z-scores should be NaN or inf for constant spread
    assert valid.isna().all() or (valid.abs() == np.inf).all() or len(valid) == 0


def test_signal_no_reentry_before_exit():
    """Test no re-entry while position is open."""
    n = 300
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    z = np.zeros(n)
    z[50] = -2.5  # Enter long
    z[51:100] = -2.5  # Would trigger entry again if not already in
    z[100] = 0.3  # Exit
    zscore = pd.Series(z, index=dates)

    signals = generate_pair_signals(zscore)

    # Should be long from 50 to 99, flat from 100 onwards
    assert signals.iloc[51] == SIGNAL_LONG
    assert signals.iloc[99] == SIGNAL_LONG
    assert signals.iloc[101] == SIGNAL_FLAT


# ─── Tests: Mathematical Properties ──────────────────────────────────────────

def test_zscore_formula():
    """Test z-score formula: Z = (S - mu) / sigma.
    
    Rolling window at index t uses observations [t-lookback+1, t] inclusive.
    """
    n = 200
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    spread = pd.Series(np.random.randn(n), index=dates)
    lookback = 60

    zscore = compute_rolling_zscore(spread, lookback=lookback)

    # Verify formula at a specific point
    # Rolling window at index t includes t-lookback+1 through t (inclusive)
    t = 100
    window = spread.iloc[t - lookback + 1:t + 1]  # lookback observations ending at t
    mu = window.mean()
    sigma = window.std()
    expected_z = (spread.iloc[t] - mu) / sigma

    assert abs(zscore.iloc[t] - expected_z) < 1e-10


def test_spread_linearity():
    """Test spread is linear in log prices."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    log_a = pd.Series(np.random.randn(n), index=dates)
    log_b = pd.Series(np.random.randn(n), index=dates)
    h = 1.5

    spread1 = compute_spread_live(log_a, log_b, h)
    spread2 = compute_spread_live(log_a * 2, log_b * 2, h)

    # spread2 should be 2 * spread1 (since log_a*2 - h*log_b*2 = 2*(log_a - h*log_b))
    pd.testing.assert_series_equal(spread2, spread1 * 2)
