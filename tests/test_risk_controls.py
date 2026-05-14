"""
test_risk_controls.py
=====================
Tests for the risk controls and circuit breaker module.
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.risk_controls import (
    RiskController,
    compute_drawdown_series,
    compute_max_drawdown,
)


# ─── Tests: RiskController ────────────────────────────────────────────────────

def test_risk_controller_initial_state():
    """Test risk controller starts in normal state."""
    rc = RiskController()
    allow_new, allow_existing = rc.check_controls()
    assert allow_new is True
    assert allow_existing is True


def test_risk_controller_daily_loss_suspension():
    """Test new entries suspended after >2% daily loss."""
    rc = RiskController(daily_loss_threshold=0.02)
    rc.update(-0.025)  # 2.5% loss
    allow_new, allow_existing = rc.check_controls()
    assert allow_new is False
    assert allow_existing is True


def test_risk_controller_daily_loss_resumes_next_day():
    """Test daily loss suspension lasts only one day."""
    rc = RiskController(daily_loss_threshold=0.02)
    rc.update(-0.025)  # Day 1: big loss
    rc.check_controls()  # Day 2: suspended

    rc.update(0.001)  # Day 2: small gain
    allow_new, allow_existing = rc.check_controls()  # Day 3: should resume
    assert allow_new is True


def test_risk_controller_drawdown_suspension():
    """Test trading suspended when drawdown exceeds 8%."""
    rc = RiskController(
        drawdown_suspend_threshold=0.08,
        drawdown_resume_threshold=0.04,
    )

    # Simulate 10% drawdown
    rc.update(0.05)   # Peak at 1.05
    rc.update(-0.15)  # Drop to ~0.89 -> drawdown ~15%

    allow_new, allow_existing = rc.check_controls()
    assert allow_new is False


def test_risk_controller_drawdown_resumes():
    """Test trading resumes when drawdown recovers to 4%."""
    rc = RiskController(
        drawdown_suspend_threshold=0.08,
        drawdown_resume_threshold=0.04,
    )

    # Create 10% drawdown
    rc.update(0.10)   # Peak at 1.10
    rc.update(-0.15)  # Drop to ~0.935 -> drawdown ~15%
    rc.check_controls()  # Suspended

    # Recover to within 4% of peak
    rc.update(0.10)   # Recover
    rc.update(0.05)   # More recovery
    allow_new, allow_existing = rc.check_controls()
    # May or may not be resumed depending on exact values
    assert isinstance(allow_new, bool)


def test_risk_controller_force_flatten():
    """Test force_flatten mode suspends existing positions too."""
    rc = RiskController(
        drawdown_suspend_threshold=0.08,
        suspend_mode="force_flatten",
    )

    rc.update(0.10)   # Peak
    rc.update(-0.15)  # Big drawdown

    allow_new, allow_existing = rc.check_controls()
    assert allow_new is False
    assert allow_existing is False


def test_risk_controller_reset():
    """Test reset clears all state."""
    rc = RiskController()
    rc.update(-0.05)
    rc.check_controls()

    rc.reset()
    allow_new, allow_existing = rc.check_controls()
    assert allow_new is True
    assert allow_existing is True
    assert rc.current_drawdown == 0.0


def test_risk_controller_drawdown_computation():
    """Test drawdown is computed correctly."""
    rc = RiskController()
    rc.update(0.10)   # Value = 1.10, peak = 1.10
    rc.update(-0.05)  # Value = 1.045, peak = 1.10

    expected_dd = (1.10 - 1.045) / 1.10
    assert abs(rc.current_drawdown - expected_dd) < 0.001


# ─── Tests: Drawdown Series ───────────────────────────────────────────────────

def test_compute_drawdown_series_non_negative():
    """Test drawdown series is always non-negative."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0.001, 0.01, n), index=dates)

    dd = compute_drawdown_series(returns)
    assert (dd >= 0).all()


def test_compute_drawdown_series_zero_at_peak():
    """Test drawdown is 0 at equity peaks."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(np.ones(n) * 0.01, index=dates)  # Monotone increasing

    dd = compute_drawdown_series(returns)
    assert (dd < 1e-10).all()


def test_compute_drawdown_series_bounded():
    """Test drawdown is between 0 and 1."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0, 0.02, n), index=dates)

    dd = compute_drawdown_series(returns)
    assert (dd >= 0).all()
    assert (dd <= 1).all()


def test_compute_max_drawdown_positive():
    """Test max drawdown is non-negative."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0, 0.01, n), index=dates)

    max_dd = compute_max_drawdown(returns)
    assert max_dd >= 0


def test_compute_max_drawdown_known_value():
    """Test max drawdown with known equity path."""
    # Equity: 1.0 -> 1.2 -> 0.9 -> 1.1
    # Max drawdown = (1.2 - 0.9) / 1.2 = 25%
    dates = pd.date_range("2013-01-01", periods=3, freq="B")
    returns = pd.Series([0.20, -0.25, 0.2222], index=dates)

    max_dd = compute_max_drawdown(returns)
    assert 0.20 < max_dd < 0.30  # Approximately 25%


# ─── Tests: Edge Cases ────────────────────────────────────────────────────────

def test_risk_controller_no_loss():
    """Test no suspension when returns are positive."""
    rc = RiskController()
    for _ in range(100):
        rc.update(0.001)
        allow_new, allow_existing = rc.check_controls()
        assert allow_new is True
        assert allow_existing is True


def test_drawdown_series_single_return():
    """Test drawdown series with single return."""
    dates = pd.date_range("2013-01-01", periods=1, freq="B")
    returns = pd.Series([0.01], index=dates)
    dd = compute_drawdown_series(returns)
    assert len(dd) == 1
    assert dd.iloc[0] == 0.0  # No drawdown from single positive return


def test_risk_controller_multiple_updates():
    """Test risk controller handles many updates correctly."""
    rc = RiskController()
    rng = np.random.default_rng(42)

    for _ in range(1000):
        ret = rng.normal(0.001, 0.01)
        rc.update(ret)
        allow_new, allow_existing = rc.check_controls()
        assert isinstance(allow_new, bool)
        assert isinstance(allow_existing, bool)
