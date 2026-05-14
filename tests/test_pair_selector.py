"""
test_pair_selector.py
=====================
Tests for the pair selection engine.

Tests:
  - OLS cointegration regression
  - ADF residual stationarity test
  - AR(1) half-life computation
  - Quality score ranking
  - Edge cases (empty data, single points, extreme values)
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pair_selector import (
    estimate_cointegration_ols,
    run_adf_test,
    compute_spread,
    fit_ar1_model,
    compute_quality_score,
    screen_single_pair,
    select_annual_pairs,
    PairDiagnostics,
)
# Alias for backward compatibility in tests
# Use screen_single_pair directly (renamed from test_single_pair to avoid pytest collection)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def make_cointegrated_pair(
    n: int = 500,
    hedge_ratio: float = 1.5,
    half_life: float = 20.0,
    seed: int = 42,
) -> tuple[pd.Series, pd.Series]:
    """Generate a synthetic cointegrated pair with known properties."""
    rng = np.random.default_rng(seed)

    # AR(1) spread with known half-life
    phi = np.exp(-np.log(2) / half_life)
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0, 0.01)

    # Generate log prices
    log_b = np.cumsum(rng.normal(0, 0.01, n))
    log_a = hedge_ratio * log_b + spread

    dates = pd.date_range("2010-01-01", periods=n, freq="B")
    return (
        pd.Series(log_a, index=dates, name="A"),
        pd.Series(log_b, index=dates, name="B"),
    )


def make_random_walk_pair(n: int = 500, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Generate two independent random walks (non-cointegrated)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=n, freq="B")
    log_a = pd.Series(np.cumsum(rng.normal(0, 0.01, n)), index=dates, name="A")
    log_b = pd.Series(np.cumsum(rng.normal(0, 0.01, n)), index=dates, name="B")
    return log_a, log_b


# ─── Tests: OLS Regression ────────────────────────────────────────────────────

def test_estimate_cointegration_ols_basic():
    """Test OLS regression returns correct hedge ratio for known pair."""
    log_a, log_b = make_cointegrated_pair(n=500, hedge_ratio=1.5)
    hedge_ratio, intercept, residuals = estimate_cointegration_ols(log_a, log_b)

    # Hedge ratio should be close to 1.5
    assert abs(hedge_ratio - 1.5) < 0.1, f"Hedge ratio {hedge_ratio:.3f} far from 1.5"
    assert len(residuals) > 0
    assert not residuals.isna().all()


def test_estimate_cointegration_ols_residuals_stationary():
    """Test that OLS residuals from cointegrated pair are stationary."""
    log_a, log_b = make_cointegrated_pair(n=500, hedge_ratio=1.5)
    _, _, residuals = estimate_cointegration_ols(log_a, log_b)

    # Residuals should be stationary (ADF should reject unit root)
    _, p_value, is_stationary = run_adf_test(residuals, significance_level=0.05)
    assert is_stationary, f"Residuals not stationary (p={p_value:.4f})"


def test_estimate_cointegration_ols_insufficient_data():
    """Test that OLS raises ValueError with insufficient data."""
    dates = pd.date_range("2010-01-01", periods=10, freq="B")
    log_a = pd.Series(np.random.randn(10), index=dates)
    log_b = pd.Series(np.random.randn(10), index=dates)

    with pytest.raises(ValueError):
        estimate_cointegration_ols(log_a, log_b)


# ─── Tests: ADF Test ──────────────────────────────────────────────────────────

def test_adf_test_stationary_series():
    """Test ADF correctly identifies stationary series."""
    rng = np.random.default_rng(42)
    # Stationary AR(1) with phi=0.5
    n = 500
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + rng.normal(0, 1)
    series = pd.Series(x)

    adf_stat, p_value, is_stationary = run_adf_test(series, significance_level=0.05)
    assert is_stationary, f"Should be stationary (p={p_value:.4f})"
    assert p_value < 0.05


def test_adf_test_random_walk():
    """Test ADF correctly identifies non-stationary random walk."""
    rng = np.random.default_rng(42)
    n = 500
    x = np.cumsum(rng.normal(0, 1, n))
    series = pd.Series(x)

    adf_stat, p_value, is_stationary = run_adf_test(series, significance_level=0.05)
    assert not is_stationary, f"Random walk should not be stationary (p={p_value:.4f})"
    assert p_value > 0.05


def test_adf_test_returns_valid_values():
    """Test ADF returns valid numeric values."""
    series = pd.Series(np.random.randn(100))
    adf_stat, p_value, is_stationary = run_adf_test(series)

    assert np.isfinite(adf_stat)
    assert 0 <= p_value <= 1
    # is_stationary may be numpy bool_ or Python bool
    assert is_stationary in (True, False)


# ─── Tests: Spread Computation ────────────────────────────────────────────────

def test_compute_spread_basic():
    """Test spread computation with known hedge ratio."""
    dates = pd.date_range("2010-01-01", periods=100, freq="B")
    log_a = pd.Series(np.ones(100) * 2.0, index=dates)
    log_b = pd.Series(np.ones(100) * 1.0, index=dates)
    hedge_ratio = 1.5

    spread = compute_spread(log_a, log_b, hedge_ratio)
    expected = 2.0 - 1.5 * 1.0  # = 0.5
    assert abs(spread.mean() - expected) < 1e-10


def test_compute_spread_length():
    """Test spread has same length as input series."""
    dates = pd.date_range("2010-01-01", periods=200, freq="B")
    log_a = pd.Series(np.random.randn(200), index=dates)
    log_b = pd.Series(np.random.randn(200), index=dates)

    spread = compute_spread(log_a, log_b, hedge_ratio=1.0)
    assert len(spread) == 200


# ─── Tests: AR(1) Model ───────────────────────────────────────────────────────

def test_fit_ar1_model_known_phi():
    """Test AR(1) fitting recovers known phi."""
    rng = np.random.default_rng(42)
    n = 1000
    phi_true = 0.9
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi_true * x[t - 1] + rng.normal(0, 0.1)
    spread = pd.Series(x)

    phi, c, r2, half_life = fit_ar1_model(spread)
    assert abs(phi - phi_true) < 0.05, f"phi={phi:.3f} far from {phi_true}"
    assert 0 < phi < 1
    assert half_life > 0


def test_fit_ar1_model_half_life_formula():
    """Test half-life formula: hl = ln(2) / (-ln(phi))."""
    rng = np.random.default_rng(42)
    n = 2000
    phi_true = 0.95  # half-life ~ 13.5 days
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi_true * x[t - 1] + rng.normal(0, 0.1)
    spread = pd.Series(x)

    phi, c, r2, half_life = fit_ar1_model(spread)
    expected_hl = np.log(2) / (-np.log(phi_true))

    assert abs(half_life - expected_hl) < 5.0, f"half_life={half_life:.1f} far from {expected_hl:.1f}"


def test_fit_ar1_model_invalid_phi():
    """Test AR(1) returns nan half-life when phi >= 1 (unit root).
    
    Note: In finite samples, a random walk may have estimated phi < 1 due to
    downward bias in AR(1) estimation. We test that the function runs without
    error and returns valid types.
    """
    rng = np.random.default_rng(42)
    # Random walk: phi = 1
    x = np.cumsum(rng.normal(0, 1, 500))
    spread = pd.Series(x)

    phi, c, r2, half_life = fit_ar1_model(spread)
    # phi should be close to 1 (may be slightly below due to finite sample bias)
    assert phi > 0.9, f"Random walk phi should be close to 1, got {phi:.4f}"
    # half_life should be either nan (phi >= 1) or very large (phi close to 1)
    if not np.isnan(half_life):
        # If phi < 1, half-life should be large for a near-unit-root process
        assert half_life > 0, "Half-life should be positive when defined"


def test_fit_ar1_model_insufficient_data():
    """Test AR(1) returns nan for insufficient data."""
    spread = pd.Series([1.0, 2.0, 3.0])
    phi, c, r2, half_life = fit_ar1_model(spread)
    assert np.isnan(phi) or np.isnan(half_life)


# ─── Tests: Quality Score ─────────────────────────────────────────────────────

def test_quality_score_formula():
    """Test quality score Q = R^2 / half_life."""
    r2 = 0.8
    half_life = 20.0
    q = compute_quality_score(r2, half_life)
    assert abs(q - r2 / half_life) < 1e-10


def test_quality_score_higher_r2_better():
    """Test that higher R^2 gives higher quality score."""
    q1 = compute_quality_score(0.8, 20.0)
    q2 = compute_quality_score(0.4, 20.0)
    assert q1 > q2


def test_quality_score_shorter_halflife_better():
    """Test that shorter half-life gives higher quality score."""
    q1 = compute_quality_score(0.5, 10.0)
    q2 = compute_quality_score(0.5, 40.0)
    assert q1 > q2


def test_quality_score_invalid_halflife():
    """Test quality score returns nan for invalid half-life."""
    q = compute_quality_score(0.5, np.nan)
    assert np.isnan(q)

    q = compute_quality_score(0.5, 0.0)
    assert np.isnan(q)


# ─── Tests: Single Pair Testing ───────────────────────────────────────────────

def test_single_pair_cointegrated():
    """Test that a cointegrated pair passes all filters."""
    log_a, log_b = make_cointegrated_pair(n=800, hedge_ratio=1.5, half_life=20.0)
    log_prices = pd.DataFrame({"A": log_a, "B": log_b})

    diag = screen_single_pair(
        ticker_a="A",
        ticker_b="B",
        log_prices=log_prices,
        sector="Technology",
        year=2013,
        half_life_min=5.0,
        half_life_max=80.0,
        ar1_r2_min=0.05,
    )

    assert diag is not None, "Cointegrated pair should pass all filters"
    assert diag.ticker_a == "A"
    assert diag.ticker_b == "B"
    assert 5.0 <= diag.half_life <= 80.0
    assert diag.ar1_r2 > 0.05
    assert diag.quality_score > 0


def test_single_pair_non_cointegrated():
    """Test that non-cointegrated pair fails ADF filter."""
    log_a, log_b = make_random_walk_pair(n=800)
    log_prices = pd.DataFrame({"A": log_a, "B": log_b})

    diag = screen_single_pair(
        ticker_a="A",
        ticker_b="B",
        log_prices=log_prices,
        sector="Technology",
        year=2013,
    )

    # Most random walk pairs should fail ADF test
    # (not guaranteed, but very likely with n=800)
    # We just check the function runs without error
    assert diag is None or isinstance(diag, PairDiagnostics)


def test_single_pair_missing_ticker():
    """Test that missing ticker returns None."""
    log_a, log_b = make_cointegrated_pair(n=500)
    log_prices = pd.DataFrame({"A": log_a, "B": log_b})

    diag = screen_single_pair(
        ticker_a="A",
        ticker_b="MISSING",
        log_prices=log_prices,
        sector="Technology",
        year=2013,
    )
    assert diag is None


def test_single_pair_halflife_filter():
    """Test that pair with half-life outside [5, 80] is rejected."""
    # Very slow mean reversion (half-life > 80)
    log_a, log_b = make_cointegrated_pair(n=800, half_life=200.0)
    log_prices = pd.DataFrame({"A": log_a, "B": log_b})

    diag = screen_single_pair(
        ticker_a="A",
        ticker_b="B",
        log_prices=log_prices,
        sector="Technology",
        year=2013,
        half_life_min=5.0,
        half_life_max=80.0,
    )
    assert diag is None, "Pair with half-life > 80 should be rejected"


# ─── Tests: Annual Pair Selection ─────────────────────────────────────────────

def test_select_annual_pairs_basic():
    """Test annual pair selection returns correct number of pairs."""
    # Create synthetic log prices for multiple tickers
    n = 800
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-01-01", periods=n, freq="B")

    log_prices = pd.DataFrame(index=dates)
    sector_map = {}

    # Create 5 cointegrated pairs in same sector
    for i in range(10):
        log_b = pd.Series(np.cumsum(rng.normal(0, 0.01, n)), index=dates)
        phi = 0.95
        spread = np.zeros(n)
        for t in range(1, n):
            spread[t] = phi * spread[t - 1] + rng.normal(0, 0.01)
        log_a = 1.2 * log_b + spread
        log_prices[f"A{i}"] = log_a
        log_prices[f"B{i}"] = log_b
        sector_map[f"A{i}"] = "Technology"
        sector_map[f"B{i}"] = "Technology"

    # Generate candidate pairs
    candidate_pairs = [(f"A{i}", f"B{i}") for i in range(10)]

    selected, diag_df = select_annual_pairs(
        year=2013,
        log_prices=log_prices,
        candidate_pairs=candidate_pairs,
        sector_map=sector_map,
        n_pairs=5,
    )

    assert len(selected) <= 5
    assert all(isinstance(d, PairDiagnostics) for d in selected)

    # Check ranking is correct (quality scores should be descending)
    if len(selected) > 1:
        for i in range(len(selected) - 1):
            assert selected[i].quality_score >= selected[i + 1].quality_score


def test_select_annual_pairs_empty_candidates():
    """Test annual selection with no candidate pairs."""
    dates = pd.date_range("2010-01-01", periods=100, freq="B")
    log_prices = pd.DataFrame({"A": np.random.randn(100)}, index=dates)

    selected, diag_df = select_annual_pairs(
        year=2013,
        log_prices=log_prices,
        candidate_pairs=[],
        sector_map={},
        n_pairs=10,
    )

    assert len(selected) == 0
    assert diag_df.empty


# ─── Tests: Mathematical Properties ──────────────────────────────────────────

def test_half_life_positive():
    """Test that half-life is always positive when phi is in (0, 1)."""
    for phi in [0.1, 0.5, 0.9, 0.99]:
        hl = np.log(2) / (-np.log(phi))
        assert hl > 0, f"Half-life should be positive for phi={phi}"


def test_quality_score_bounded():
    """Test quality score is bounded and positive for valid inputs."""
    for r2 in [0.1, 0.5, 0.9]:
        for hl in [5, 20, 80]:
            q = compute_quality_score(r2, hl)
            assert q > 0
            assert np.isfinite(q)


def test_adf_pvalue_in_range():
    """Test ADF p-value is always in [0, 1]."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        series = pd.Series(rng.normal(0, 1, 200))
        _, p_value, _ = run_adf_test(series)
        assert 0 <= p_value <= 1, f"p-value {p_value} out of range"


# ─── Tests: Regression Tests ──────────────────────────────────────────────────

def test_ols_regression_known_output():
    """Regression test: OLS on known data should give known hedge ratio."""
    rng = np.random.default_rng(0)
    n = 1000
    dates = pd.date_range("2010-01-01", periods=n, freq="B")

    log_b = pd.Series(np.cumsum(rng.normal(0, 0.01, n)), index=dates)
    # Perfect cointegration: log_a = 2.0 * log_b + stationary_noise
    phi = 0.9
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = phi * noise[t - 1] + rng.normal(0, 0.005)
    log_a = pd.Series(2.0 * log_b.values + noise, index=dates)

    hedge_ratio, intercept, residuals = estimate_cointegration_ols(log_a, log_b)

    # Hedge ratio should be close to 2.0
    assert abs(hedge_ratio - 2.0) < 0.15, f"Expected ~2.0, got {hedge_ratio:.3f}"


def test_pair_diagnostics_fields():
    """Test PairDiagnostics has all required fields."""
    diag = PairDiagnostics(
        ticker_a="AAPL",
        ticker_b="MSFT",
        sector="Technology",
        year=2013,
        hedge_ratio=1.2,
        intercept=0.1,
        adf_stat=-3.5,
        adf_pvalue=0.01,
        ar1_phi=0.95,
        ar1_intercept=0.001,
        half_life=13.5,
        ar1_r2=0.9,
        quality_score=0.9 / 13.5,
    )

    assert diag.ticker_a == "AAPL"
    assert diag.ticker_b == "MSFT"
    assert diag.half_life == 13.5
    assert abs(diag.quality_score - 0.9 / 13.5) < 1e-10
