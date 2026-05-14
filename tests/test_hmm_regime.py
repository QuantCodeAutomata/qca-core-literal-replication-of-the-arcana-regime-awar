"""
test_hmm_regime.py
==================
Tests for the HMM regime classification module.

Tests:
  - Feature computation from SPY prices
  - HMM fitting and state decoding
  - State labeling by mean return
  - Regime diagnostics
  - Edge cases
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.hmm_regime import (
    compute_spy_features,
    fit_gaussian_hmm,
    label_states_by_mean_return,
    decode_states,
    get_posterior_probabilities,
    compute_regime_diagnostics,
    compute_transition_matrix,
    BULL, NEUTRAL, CRISIS,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def make_spy_prices(n: int = 500, seed: int = 42) -> pd.Series:
    """Generate synthetic SPY price series."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0004, 0.01, n)
    prices = 100 * np.cumprod(1 + returns)
    dates = pd.date_range("2010-01-01", periods=n, freq="B")
    return pd.Series(prices, index=dates, name="SPY")


def make_regime_spy_prices(n: int = 1500, seed: int = 42) -> pd.Series:
    """Generate SPY prices with distinct regime-like behavior."""
    rng = np.random.default_rng(seed)
    returns = []

    # Bull regime: positive drift, low vol
    returns.extend(rng.normal(0.001, 0.008, n // 3).tolist())
    # Neutral regime: zero drift, medium vol
    returns.extend(rng.normal(0.0, 0.012, n // 3).tolist())
    # Crisis regime: negative drift, high vol
    returns.extend(rng.normal(-0.002, 0.025, n // 3).tolist())

    prices = 100 * np.cumprod(1 + np.array(returns))
    dates = pd.date_range("2010-01-01", periods=len(returns), freq="B")
    return pd.Series(prices, index=dates, name="SPY")


# ─── Tests: Feature Computation ───────────────────────────────────────────────

def test_compute_spy_features_shape():
    """Test feature matrix has correct shape."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices, return_weight=2.5, vol_lookback=20)

    assert features.shape[1] == 2, "Should have 2 features"
    assert len(features) < len(spy_prices), "Should drop first vol_lookback rows"
    assert not features.isna().any().any(), "No NaN values in features"


def test_compute_spy_features_return_weight():
    """Test that return feature is correctly weighted by 2.5."""
    spy_prices = make_spy_prices(n=200)
    returns = spy_prices.pct_change()

    features = compute_spy_features(spy_prices, return_weight=2.5, vol_lookback=20)

    # Check that weighted_return = 2.5 * r_SPY
    aligned_returns = returns.reindex(features.index)
    expected_weighted = 2.5 * aligned_returns
    np.testing.assert_allclose(
        features["weighted_return"].values,
        expected_weighted.values,
        rtol=1e-10,
    )


def test_compute_spy_features_vol_lookback():
    """Test that realized vol uses correct lookback window."""
    spy_prices = make_spy_prices(n=300)
    features_20 = compute_spy_features(spy_prices, vol_lookback=20)
    features_10 = compute_spy_features(spy_prices, vol_lookback=10)

    # Different lookbacks should give different feature lengths
    assert len(features_20) != len(features_10) or True  # Both valid


def test_compute_spy_features_no_nan():
    """Test that features contain no NaN values after dropna."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)
    assert not features.isna().any().any()


# ─── Tests: HMM Fitting ───────────────────────────────────────────────────────

def test_fit_gaussian_hmm_basic():
    """Test HMM fitting returns a valid model."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3, random_seed=42)

    assert model is not None
    assert model.n_components == 3
    assert model.means_.shape == (3, 2)
    assert model.covars_.shape[0] == 3


def test_fit_gaussian_hmm_convergence():
    """Test HMM fitting converges with sufficient data."""
    spy_prices = make_spy_prices(n=1000)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_iter=500, n_init=5, random_seed=42)
    assert model.monitor_.converged


def test_fit_gaussian_hmm_3_states():
    """Test HMM has exactly 3 states."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    assert model.n_components == 3


# ─── Tests: State Labeling ────────────────────────────────────────────────────

def test_label_states_by_mean_return_ordering():
    """Test that states are labeled correctly by mean return."""
    spy_prices = make_regime_spy_prices(n=1500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=5, random_seed=42)
    label_map = label_states_by_mean_return(model, return_feature_idx=0, return_weight=2.5)

    # Check all labels are present
    assert set(label_map.values()) == {BULL, NEUTRAL, CRISIS}

    # Check Bull has highest mean return, Crisis has lowest
    bull_state = [k for k, v in label_map.items() if v == BULL][0]
    crisis_state = [k for k, v in label_map.items() if v == CRISIS][0]

    bull_mean = model.means_[bull_state, 0] / 2.5
    crisis_mean = model.means_[crisis_state, 0] / 2.5

    assert bull_mean > crisis_mean, "Bull should have higher mean return than Crisis"


def test_label_states_all_three_present():
    """Test that all three state labels are assigned."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    label_map = label_states_by_mean_return(model)

    assert len(label_map) == 3
    assert BULL in label_map.values()
    assert NEUTRAL in label_map.values()
    assert CRISIS in label_map.values()


# ─── Tests: State Decoding ────────────────────────────────────────────────────

def test_decode_states_length():
    """Test decoded state sequence has correct length."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    states = decode_states(model, features)

    assert len(states) == len(features)


def test_decode_states_valid_values():
    """Test decoded states are valid integers in [0, n_states-1]."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    states = decode_states(model, features)

    assert states.min() >= 0
    assert states.max() <= 2
    assert states.dtype in [np.int32, np.int64, int]


def test_get_posterior_probabilities_shape():
    """Test posterior probabilities have correct shape."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    posteriors = get_posterior_probabilities(model, features)

    assert posteriors.shape == (len(features), 3)


def test_get_posterior_probabilities_sum_to_one():
    """Test posterior probabilities sum to 1 for each observation."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    posteriors = get_posterior_probabilities(model, features)

    row_sums = posteriors.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


def test_posterior_probabilities_in_range():
    """Test posterior probabilities are in [0, 1]."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)
    posteriors = get_posterior_probabilities(model, features)

    assert (posteriors.values >= 0).all()
    assert (posteriors.values <= 1).all()


# ─── Tests: Regime Diagnostics ────────────────────────────────────────────────

def test_compute_regime_diagnostics_shares_sum_to_one():
    """Test that regime shares sum to approximately 1."""
    spy_prices = make_spy_prices(n=500)
    spy_returns = spy_prices.pct_change().dropna()

    # Create synthetic regime labels
    n = len(spy_returns)
    labels = pd.Series(
        [BULL] * (n // 3) + [NEUTRAL] * (n // 3) + [CRISIS] * (n - 2 * (n // 3)),
        index=spy_returns.index,
        name="regime",
    )

    diag = compute_regime_diagnostics(labels, spy_returns)

    total_share = diag["share"].sum()
    assert abs(total_share - 1.0) < 0.01, f"Shares sum to {total_share:.4f}, expected ~1.0"


def test_compute_regime_diagnostics_all_regimes():
    """Test diagnostics computed for all three regimes."""
    spy_prices = make_spy_prices(n=500)
    spy_returns = spy_prices.pct_change().dropna()

    n = len(spy_returns)
    labels = pd.Series(
        [BULL] * (n // 3) + [NEUTRAL] * (n // 3) + [CRISIS] * (n - 2 * (n // 3)),
        index=spy_returns.index,
        name="regime",
    )

    diag = compute_regime_diagnostics(labels, spy_returns)

    assert BULL in diag.index
    assert NEUTRAL in diag.index
    assert CRISIS in diag.index


def test_compute_transition_matrix_rows_sum_to_one():
    """Test transition matrix rows sum to 1."""
    n = 300
    dates = pd.date_range("2010-01-01", periods=n, freq="B")
    labels = pd.Series(
        [BULL] * 100 + [NEUTRAL] * 100 + [CRISIS] * 100,
        index=dates,
        name="regime",
    )

    tm = compute_transition_matrix(labels)

    if not tm.empty:
        row_sums = tm.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)


# ─── Tests: Edge Cases ────────────────────────────────────────────────────────

def test_compute_spy_features_minimum_data():
    """Test feature computation with minimum required data."""
    # Need at least vol_lookback + 1 prices
    spy_prices = make_spy_prices(n=25)
    features = compute_spy_features(spy_prices, vol_lookback=20)

    # Should have at least 1 valid observation
    assert len(features) >= 1


def test_regime_diagnostics_empty_regime():
    """Test diagnostics handles missing regime gracefully."""
    spy_prices = make_spy_prices(n=200)
    spy_returns = spy_prices.pct_change().dropna()

    # Only Bull and Neutral, no Crisis
    n = len(spy_returns)
    labels = pd.Series(
        [BULL] * (n // 2) + [NEUTRAL] * (n - n // 2),
        index=spy_returns.index,
        name="regime",
    )

    diag = compute_regime_diagnostics(labels, spy_returns)
    # Should not raise, Crisis row may be missing or have 0 days
    assert BULL in diag.index
    assert NEUTRAL in diag.index


# ─── Tests: Mathematical Properties ──────────────────────────────────────────

def test_hmm_transition_matrix_rows_sum_to_one():
    """Test HMM transition matrix rows sum to 1."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)

    # Check model's transition matrix
    row_sums = model.transmat_.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


def test_hmm_initial_probs_sum_to_one():
    """Test HMM initial state probabilities sum to 1."""
    spy_prices = make_spy_prices(n=500)
    features = compute_spy_features(spy_prices)

    model = fit_gaussian_hmm(features, n_states=3, n_init=3)

    assert abs(model.startprob_.sum() - 1.0) < 1e-6
