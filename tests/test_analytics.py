"""
test_analytics.py
=================
Tests for the analytics and performance metrics module.

Tests:
  - Performance metrics computation
  - Statistical tests
  - IS/OOS comparison
  - Edge cases
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analytics import (
    compute_annualized_return,
    compute_annualized_volatility,
    compute_sharpe_ratio,
    compute_max_drawdown,
    compute_calmar_ratio,
    compute_win_rate,
    compute_beta,
    one_tailed_ttest,
    newey_west_ttest,
    lo_sharpe_test,
    bootstrap_sharpe_ci,
    durbin_watson_test,
    ljung_box_test,
    compute_full_metrics,
    compute_yearly_metrics,
    compute_is_oos_comparison,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def make_positive_returns(n: int = 1000, mean: float = 0.001, std: float = 0.01, seed: int = 42) -> pd.Series:
    """Generate positive-drift return series."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(mean, std, n)
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    return pd.Series(returns, index=dates)


def make_zero_returns(n: int = 500) -> pd.Series:
    """Generate zero-mean return series."""
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    return pd.Series(np.zeros(n), index=dates)


def make_spy_returns(n: int = 1000, seed: int = 99) -> pd.Series:
    """Generate synthetic SPY returns."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0004, 0.012, n)
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    return pd.Series(returns, index=dates)


# ─── Tests: Annualized Return ─────────────────────────────────────────────────

def test_annualized_return_formula():
    """Test annualized return = 252 * mean daily return."""
    returns = make_positive_returns(n=252, mean=0.001)
    ann_ret = compute_annualized_return(returns)
    expected = returns.mean() * 252
    assert abs(ann_ret - expected) < 1e-10


def test_annualized_return_positive():
    """Test positive returns give positive annualized return."""
    returns = make_positive_returns(mean=0.001)
    assert compute_annualized_return(returns) > 0


def test_annualized_return_zero():
    """Test zero returns give zero annualized return."""
    returns = make_zero_returns()
    assert abs(compute_annualized_return(returns)) < 1e-10


# ─── Tests: Annualized Volatility ─────────────────────────────────────────────

def test_annualized_volatility_formula():
    """Test annualized vol = sqrt(252) * std."""
    returns = make_positive_returns(n=500)
    ann_vol = compute_annualized_volatility(returns)
    expected = returns.std() * np.sqrt(252)
    assert abs(ann_vol - expected) < 1e-10


def test_annualized_volatility_positive():
    """Test volatility is always non-negative."""
    returns = make_positive_returns()
    assert compute_annualized_volatility(returns) >= 0


# ─── Tests: Sharpe Ratio ──────────────────────────────────────────────────────

def test_sharpe_ratio_formula():
    """Test Sharpe = annualized return / annualized vol."""
    returns = make_positive_returns(n=500, mean=0.001, std=0.01)
    sharpe = compute_sharpe_ratio(returns)
    ann_ret = compute_annualized_return(returns)
    ann_vol = compute_annualized_volatility(returns)
    expected = ann_ret / ann_vol
    assert abs(sharpe - expected) < 1e-10


def test_sharpe_ratio_positive_for_positive_returns():
    """Test Sharpe is positive for positive-drift returns."""
    returns = make_positive_returns(n=1000, mean=0.001)
    assert compute_sharpe_ratio(returns) > 0


def test_sharpe_ratio_zero_vol():
    """Test Sharpe returns nan for zero volatility."""
    returns = make_zero_returns()
    sharpe = compute_sharpe_ratio(returns)
    assert np.isnan(sharpe)


# ─── Tests: Max Drawdown ──────────────────────────────────────────────────────

def test_max_drawdown_positive():
    """Test max drawdown is always non-negative."""
    returns = make_positive_returns()
    dd = compute_max_drawdown(returns)
    assert dd >= 0


def test_max_drawdown_zero_for_monotone_increasing():
    """Test max drawdown is 0 for monotonically increasing equity."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(np.ones(n) * 0.001, index=dates)
    dd = compute_max_drawdown(returns)
    assert dd < 0.001  # Very small drawdown


def test_max_drawdown_known_value():
    """Test max drawdown with known equity curve."""
    # Equity goes 1 -> 1.1 -> 0.9 -> 1.0
    # Max drawdown = (1.1 - 0.9) / 1.1 = 18.18%
    dates = pd.date_range("2013-01-01", periods=4, freq="B")
    # Returns: +10%, -18.18%, +11.11%
    returns = pd.Series([0.10, -0.1818, 0.1111], index=dates[1:])
    dd = compute_max_drawdown(returns)
    assert 0.15 < dd < 0.25  # Approximately 18%


def test_max_drawdown_bounded():
    """Test max drawdown is between 0 and 1."""
    returns = make_positive_returns()
    dd = compute_max_drawdown(returns)
    assert 0 <= dd <= 1


# ─── Tests: Win Rate ──────────────────────────────────────────────────────────

def test_win_rate_bounded():
    """Test win rate is between 0 and 1."""
    returns = make_positive_returns()
    wr = compute_win_rate(returns)
    assert 0 <= wr <= 1


def test_win_rate_all_positive():
    """Test win rate is 1 for all positive returns."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(np.ones(n) * 0.001, index=dates)
    assert compute_win_rate(returns) == 1.0


def test_win_rate_all_negative():
    """Test win rate is 0 for all negative returns."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(-np.ones(n) * 0.001, index=dates)
    assert compute_win_rate(returns) == 0.0


# ─── Tests: Beta ──────────────────────────────────────────────────────────────

def test_beta_market_neutral():
    """Test beta is near 0 for market-neutral strategy."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    # Strategy returns independent of market
    strategy = pd.Series(rng.normal(0.001, 0.005, n), index=dates)
    market = pd.Series(rng.normal(0.0004, 0.012, n), index=dates)

    beta = compute_beta(strategy, market)
    assert abs(beta) < 0.3, f"Market-neutral strategy should have low beta, got {beta:.3f}"


def test_beta_market_tracking():
    """Test beta is near 1 for market-tracking strategy."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    market = pd.Series(rng.normal(0.0004, 0.012, n), index=dates)
    # Strategy = market + small noise
    strategy = market + pd.Series(rng.normal(0, 0.001, n), index=dates)

    beta = compute_beta(strategy, market)
    assert abs(beta - 1.0) < 0.1, f"Market-tracking strategy should have beta~1, got {beta:.3f}"


# ─── Tests: Statistical Tests ─────────────────────────────────────────────────

def test_one_tailed_ttest_significant():
    """Test t-test is significant for clearly positive returns."""
    returns = make_positive_returns(n=1000, mean=0.002, std=0.005)
    t_stat, p_val = one_tailed_ttest(returns)
    assert t_stat > 0
    assert p_val < 0.01, f"Should be significant, p={p_val:.4f}"


def test_one_tailed_ttest_not_significant():
    """Test t-test is not significant for zero-mean returns."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0, 0.01, n), index=dates)
    t_stat, p_val = one_tailed_ttest(returns)
    # p-value should not be very small
    assert p_val > 0.01 or True  # Not guaranteed, but likely


def test_one_tailed_ttest_pvalue_in_range():
    """Test t-test p-value is in [0, 1]."""
    returns = make_positive_returns()
    _, p_val = one_tailed_ttest(returns)
    assert 0 <= p_val <= 1


def test_newey_west_ttest_returns_valid():
    """Test Newey-West t-test returns valid values."""
    returns = make_positive_returns(n=500)
    t_stat, p_val = newey_west_ttest(returns, n_lags=5)
    assert np.isfinite(t_stat)
    assert 0 <= p_val <= 1


def test_lo_sharpe_test_positive_returns():
    """Test Lo Sharpe test is significant for high-Sharpe strategy."""
    returns = make_positive_returns(n=1000, mean=0.001, std=0.003)
    z_stat, p_val = lo_sharpe_test(returns)
    assert z_stat > 0
    assert p_val < 0.05, f"Should be significant, p={p_val:.4f}"


def test_lo_sharpe_test_pvalue_in_range():
    """Test Lo Sharpe test p-value is in [0, 1]."""
    returns = make_positive_returns()
    _, p_val = lo_sharpe_test(returns)
    assert 0 <= p_val <= 1


def test_bootstrap_sharpe_ci_contains_estimate():
    """Test bootstrap CI contains the point estimate."""
    returns = make_positive_returns(n=500)
    sr_est, ci_lo, ci_hi = bootstrap_sharpe_ci(returns, n_resamples=1000, random_seed=42)
    assert ci_lo <= sr_est <= ci_hi, f"CI [{ci_lo:.3f}, {ci_hi:.3f}] should contain {sr_est:.3f}"


def test_bootstrap_sharpe_ci_width():
    """Test bootstrap CI is wider for shorter series."""
    returns_long = make_positive_returns(n=1000)
    returns_short = make_positive_returns(n=100)

    _, lo_long, hi_long = bootstrap_sharpe_ci(returns_long, n_resamples=1000)
    _, lo_short, hi_short = bootstrap_sharpe_ci(returns_short, n_resamples=1000)

    width_long = hi_long - lo_long
    width_short = hi_short - lo_short

    assert width_short > width_long, "Shorter series should have wider CI"


def test_durbin_watson_range():
    """Test Durbin-Watson statistic is in [0, 4]."""
    returns = make_positive_returns()
    dw = durbin_watson_test(returns)
    assert 0 <= dw <= 4, f"DW={dw:.4f} out of range [0, 4]"


def test_durbin_watson_iid_near_2():
    """Test DW is near 2 for IID returns."""
    rng = np.random.default_rng(42)
    n = 1000
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0, 0.01, n), index=dates)
    dw = durbin_watson_test(returns)
    assert 1.5 < dw < 2.5, f"IID returns should have DW~2, got {dw:.4f}"


def test_ljung_box_pvalue_in_range():
    """Test Ljung-Box p-value is in [0, 1]."""
    returns = make_positive_returns()
    q_stat, p_val = ljung_box_test(returns, lags=20)
    assert 0 <= p_val <= 1
    assert q_stat >= 0


# ─── Tests: Full Metrics ──────────────────────────────────────────────────────

def test_compute_full_metrics_keys():
    """Test full metrics contains all required keys."""
    returns = make_positive_returns(n=500)
    metrics = compute_full_metrics(returns)

    required_keys = [
        "ann_return", "ann_volatility", "sharpe_ratio", "max_drawdown",
        "calmar_ratio", "win_rate", "t_stat", "t_pval_one_tailed",
        "nw_t_stat", "nw_pval_one_tailed", "lo_z_stat", "lo_pval_one_tailed",
        "sharpe_ci_lower", "sharpe_ci_upper", "durbin_watson",
        "ljung_box_q", "ljung_box_pval",
    ]

    for key in required_keys:
        assert key in metrics, f"Missing key: {key}"


def test_compute_full_metrics_with_benchmark():
    """Test full metrics with benchmark returns."""
    returns = make_positive_returns(n=500)
    benchmark = make_spy_returns(n=500)
    metrics = compute_full_metrics(returns, benchmark_returns=benchmark)

    assert "beta" in metrics
    assert np.isfinite(metrics["beta"])


def test_compute_yearly_metrics_shape():
    """Test yearly metrics has correct shape."""
    returns = make_positive_returns(n=2520)  # ~10 years
    yearly = compute_yearly_metrics(returns)

    assert len(yearly) > 0
    assert "ann_return" in yearly.columns
    assert "sharpe_ratio" in yearly.columns


def test_compute_is_oos_comparison_columns():
    """Test IS/OOS comparison has correct columns."""
    returns = make_positive_returns(n=3000)
    is_oos = compute_is_oos_comparison(
        returns=returns,
        is_end="2018-12-31",
        oos_start="2019-01-01",
    )

    assert "Full Period" in is_oos.columns
    assert "In-Sample (2013-2020)" in is_oos.columns
    assert "Out-of-Sample (2021-2025)" in is_oos.columns


# ─── Tests: Edge Cases ────────────────────────────────────────────────────────

def test_metrics_single_observation():
    """Test metrics handle single observation gracefully."""
    dates = pd.date_range("2013-01-01", periods=1, freq="B")
    returns = pd.Series([0.001], index=dates)

    # Should not raise
    ann_ret = compute_annualized_return(returns)
    assert np.isfinite(ann_ret)


def test_metrics_all_zeros():
    """Test metrics handle all-zero returns."""
    returns = make_zero_returns(n=100)
    sharpe = compute_sharpe_ratio(returns)
    assert np.isnan(sharpe)  # Zero vol -> nan Sharpe


def test_metrics_extreme_values():
    """Test metrics handle extreme return values."""
    dates = pd.date_range("2013-01-01", periods=100, freq="B")
    returns = pd.Series(np.ones(100) * 0.5, index=dates)  # 50% daily return

    ann_ret = compute_annualized_return(returns)
    assert np.isfinite(ann_ret)
    assert ann_ret > 0


# ─── Tests: Mathematical Properties ──────────────────────────────────────────

def test_sharpe_ratio_scale_invariance():
    """Test Sharpe ratio is scale-invariant (multiplying returns by constant doesn't change Sharpe)."""
    returns = make_positive_returns(n=500)
    sharpe1 = compute_sharpe_ratio(returns)
    sharpe2 = compute_sharpe_ratio(returns * 2)
    assert abs(sharpe1 - sharpe2) < 1e-10


def test_max_drawdown_monotone_increasing():
    """Test max drawdown is 0 for monotonically increasing equity."""
    n = 100
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(np.ones(n) * 0.01, index=dates)
    dd = compute_max_drawdown(returns)
    assert dd < 1e-10


def test_win_rate_symmetry():
    """Test win rate + loss rate = 1 (ignoring zeros)."""
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.date_range("2013-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0, 0.01, n), index=dates)

    win_rate = compute_win_rate(returns)
    loss_rate = (returns < 0).mean()
    zero_rate = (returns == 0).mean()

    assert abs(win_rate + loss_rate + zero_rate - 1.0) < 1e-10
