"""
hmm_regime.py
=============
3-state Gaussian HMM regime classification using SPY features.

Feature vector: x_t = [2.5 * r_SPY,t, sigma20_SPY,t]
States labeled by mean SPY return: Bull (highest), Neutral (middle), Crisis (lowest).

# Using hmmlearn GaussianHMM — Context7 confirmed
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm  # Context7 confirmed

logger = logging.getLogger(__name__)

# State label constants
BULL = "Bull"
NEUTRAL = "Neutral"
CRISIS = "Crisis"
STATE_LABELS = [BULL, NEUTRAL, CRISIS]


def compute_spy_features(
    spy_prices: pd.Series,
    return_weight: float = 2.5,
    vol_lookback: int = 20,
) -> pd.DataFrame:
    """
    Compute HMM feature vector from SPY prices.

    Feature vector: x_t = [2.5 * r_SPY,t, sigma20_SPY,t]

    Parameters
    ----------
    spy_prices : pd.Series
        SPY daily adjusted close prices.
    return_weight : float
        Weight applied to daily returns (paper specifies 2.5).
    vol_lookback : int
        Rolling window for realized volatility (paper specifies 20 days).

    Returns
    -------
    pd.DataFrame
        Feature DataFrame with columns ['weighted_return', 'realized_vol'].
        First valid date is after vol_lookback days.
    """
    returns = spy_prices.pct_change()
    # 20-day trailing realized volatility (std of returns)
    realized_vol = returns.rolling(window=vol_lookback).std()

    features = pd.DataFrame({
        "weighted_return": return_weight * returns,
        "realized_vol": realized_vol,
    })

    # Drop rows with NaN (first vol_lookback days)
    features = features.dropna()
    return features


def fit_gaussian_hmm(
    features: pd.DataFrame,
    n_states: int = 3,
    covariance_type: str = "full",
    n_iter: int = 1000,
    n_init: int = 10,
    random_seed: int = 42,
) -> hmm.GaussianHMM:
    """
    Fit a Gaussian HMM to the feature matrix.

    Runs multiple random initializations and selects the best model
    by log-likelihood to avoid local optima.

    Parameters
    ----------
    features : pd.DataFrame
        Feature matrix (n_samples, n_features).
    n_states : int
        Number of hidden states (paper specifies 3).
    covariance_type : str
        Covariance type: 'full', 'diag', 'tied', 'spherical'.
        AMBIGUITY: paper does not specify; using 'full'.
    n_iter : int
        Maximum EM iterations.
    n_init : int
        Number of random initializations.
    random_seed : int
        Base random seed.

    Returns
    -------
    hmm.GaussianHMM
        Best fitted HMM model.
    """
    X = features.values.astype(np.float64)

    best_model = None
    best_score = -np.inf

    for i in range(n_init):
        seed = random_seed + i
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=seed,
            verbose=False,
        )
        try:
            model.fit(X)
            score = model.score(X)
            if score > best_score:
                best_score = score
                best_model = model
        except Exception as exc:
            logger.warning("HMM init %d failed: %s", i, exc)

    if best_model is None:
        raise RuntimeError("All HMM initializations failed.")

    logger.info(
        "HMM fitted: log-likelihood=%.4f, converged=%s",
        best_score,
        best_model.monitor_.converged,
    )
    return best_model


def label_states_by_mean_return(
    model: hmm.GaussianHMM,
    return_feature_idx: int = 0,
    return_weight: float = 2.5,
) -> dict[int, str]:
    """
    Label HMM states by mean SPY return (highest=Bull, lowest=Crisis).

    The feature vector is [2.5 * r_SPY, sigma20], so the mean SPY return
    for state k is model.means_[k, 0] / return_weight.

    Parameters
    ----------
    model : hmm.GaussianHMM
        Fitted HMM model.
    return_feature_idx : int
        Index of the return feature in the feature vector.
    return_weight : float
        Weight applied to returns in feature construction.

    Returns
    -------
    dict
        HMM state index -> label ('Bull', 'Neutral', 'Crisis').
    """
    # Extract mean of the weighted return feature for each state
    mean_weighted_returns = model.means_[:, return_feature_idx]
    # Recover actual mean SPY return
    mean_spy_returns = mean_weighted_returns / return_weight

    # Sort states by mean SPY return (descending)
    sorted_states = np.argsort(mean_spy_returns)[::-1]  # highest first

    label_map = {}
    labels = [BULL, NEUTRAL, CRISIS]
    for label_idx, state_idx in enumerate(sorted_states):
        label_map[int(state_idx)] = labels[label_idx]

    logger.info("State labels: %s", label_map)
    logger.info("Mean SPY returns by state: %s", dict(zip(range(len(mean_spy_returns)), mean_spy_returns)))
    return label_map


def decode_states(
    model: hmm.GaussianHMM,
    features: pd.DataFrame,
    algorithm: str = "viterbi",
) -> pd.Series:
    """
    Decode the most likely state sequence.

    Parameters
    ----------
    model : hmm.GaussianHMM
        Fitted HMM model.
    features : pd.DataFrame
        Feature matrix.
    algorithm : str
        Decoding algorithm: 'viterbi' or 'map' (smoothed posteriors).
        AMBIGUITY: paper does not specify; using 'viterbi' for full-sample branch.

    Returns
    -------
    pd.Series
        Integer state sequence indexed by date.
    """
    X = features.values.astype(np.float64)
    _, state_sequence = model.decode(X, algorithm=algorithm)
    return pd.Series(state_sequence, index=features.index, name="hmm_state")


def get_posterior_probabilities(
    model: hmm.GaussianHMM,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute posterior state probabilities (smoothed).

    Parameters
    ----------
    model : hmm.GaussianHMM
        Fitted HMM model.
    features : pd.DataFrame
        Feature matrix.

    Returns
    -------
    pd.DataFrame
        Posterior probabilities, shape (n_samples, n_states).
    """
    X = features.values.astype(np.float64)
    _, posteriors = model.score_samples(X)
    cols = [f"state_{i}_prob" for i in range(model.n_components)]
    return pd.DataFrame(posteriors, index=features.index, columns=cols)


def build_regime_series(
    spy_prices: pd.Series,
    return_weight: float = 2.5,
    vol_lookback: int = 20,
    n_states: int = 3,
    covariance_type: str = "full",
    n_iter: int = 1000,
    n_init: int = 10,
    random_seed: int = 42,
    decode_algorithm: str = "viterbi",
    hmm_mode: str = "full_sample_smoothed",
) -> tuple[pd.Series, pd.DataFrame, hmm.GaussianHMM, dict[int, str]]:
    """
    Full pipeline: compute features, fit HMM, decode states, label regimes.

    Parameters
    ----------
    spy_prices : pd.Series
        SPY daily adjusted close prices.
    return_weight : float
        Weight for SPY returns in feature vector.
    vol_lookback : int
        Rolling volatility lookback.
    n_states : int
        Number of HMM states.
    covariance_type : str
        HMM covariance type.
    n_iter : int
        Max EM iterations.
    n_init : int
        Number of random initializations.
    random_seed : int
        Random seed.
    decode_algorithm : str
        Decoding algorithm.
    hmm_mode : str
        'full_sample_smoothed' (literal paper branch) or 'expanding_filtered'.

    Returns
    -------
    tuple
        (regime_labels, posteriors_df, fitted_model, label_map)
        regime_labels: pd.Series with values 'Bull', 'Neutral', 'Crisis'
    """
    features = compute_spy_features(spy_prices, return_weight=return_weight, vol_lookback=vol_lookback)

    if hmm_mode == "full_sample_smoothed":
        # LITERAL PAPER BRANCH: fit on full sample (creates look-ahead)
        model = fit_gaussian_hmm(
            features,
            n_states=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            n_init=n_init,
            random_seed=random_seed,
        )
        state_sequence = decode_states(model, features, algorithm=decode_algorithm)
        posteriors = get_posterior_probabilities(model, features)

    elif hmm_mode == "expanding_filtered":
        # CAUSAL BRANCH: expanding window, no future information
        model, state_sequence, posteriors = _fit_expanding_hmm(
            features,
            n_states=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_seed=random_seed,
        )
    else:
        raise ValueError(f"Unknown hmm_mode: {hmm_mode}")

    # Label states by mean SPY return
    label_map = label_states_by_mean_return(model, return_feature_idx=0, return_weight=return_weight)

    # Map integer states to labels
    regime_labels = state_sequence.map(label_map)
    regime_labels.name = "regime"

    return regime_labels, posteriors, model, label_map


def _fit_expanding_hmm(
    features: pd.DataFrame,
    n_states: int = 3,
    covariance_type: str = "full",
    n_iter: int = 1000,
    random_seed: int = 42,
    min_train_obs: int = 252,
) -> tuple[hmm.GaussianHMM, pd.Series, pd.DataFrame]:
    """
    Fit HMM using expanding window (causal, no look-ahead).

    Fits the model on all data up to date t and predicts state at t.
    Re-fits periodically (annually) for efficiency.

    Parameters
    ----------
    features : pd.DataFrame
        Feature matrix.
    n_states : int
        Number of states.
    covariance_type : str
        Covariance type.
    n_iter : int
        Max EM iterations.
    random_seed : int
        Random seed.
    min_train_obs : int
        Minimum observations before first fit.

    Returns
    -------
    tuple
        (final_model, state_sequence, posteriors)
    """
    n = len(features)
    states = np.full(n, -1, dtype=int)
    posteriors_list = []

    # Fit annually for efficiency
    refit_dates = pd.date_range(
        start=features.index[min_train_obs],
        end=features.index[-1],
        freq="YE",
    )

    current_model = None
    current_label_map = None

    for i, date in enumerate(features.index):
        if i < min_train_obs:
            posteriors_list.append(np.full(n_states, np.nan))
            continue

        # Refit if at a refit date or first time
        if current_model is None or date in refit_dates:
            train_data = features.iloc[:i + 1]
            try:
                current_model = fit_gaussian_hmm(
                    train_data,
                    n_states=n_states,
                    covariance_type=covariance_type,
                    n_iter=n_iter,
                    n_init=3,
                    random_seed=random_seed,
                )
                current_label_map = label_states_by_mean_return(current_model)
            except Exception as exc:
                logger.warning("Expanding HMM fit failed at %s: %s", date, exc)

        if current_model is not None:
            x_t = features.iloc[i:i + 1].values.astype(np.float64)
            try:
                _, state_seq = current_model.decode(features.iloc[:i + 1].values.astype(np.float64))
                states[i] = state_seq[-1]
                _, post = current_model.score_samples(features.iloc[:i + 1].values.astype(np.float64))
                posteriors_list.append(post[-1])
            except Exception:
                states[i] = 0
                posteriors_list.append(np.full(n_states, 1.0 / n_states))
        else:
            posteriors_list.append(np.full(n_states, np.nan))

    state_series = pd.Series(states, index=features.index, name="hmm_state")
    posteriors_arr = np.array(posteriors_list)
    cols = [f"state_{i}_prob" for i in range(n_states)]
    posteriors_df = pd.DataFrame(posteriors_arr, index=features.index, columns=cols)

    return current_model, state_series, posteriors_df


def compute_regime_diagnostics(
    regime_labels: pd.Series,
    spy_returns: pd.Series,
) -> pd.DataFrame:
    """
    Compute regime-conditional diagnostics.

    Parameters
    ----------
    regime_labels : pd.Series
        Daily regime labels ('Bull', 'Neutral', 'Crisis').
    spy_returns : pd.Series
        Daily SPY returns.

    Returns
    -------
    pd.DataFrame
        Regime diagnostics: share, mean return, volatility.
    """
    aligned = pd.concat([regime_labels, spy_returns], axis=1).dropna()
    aligned.columns = ["regime", "spy_return"]

    records = []
    total = len(aligned)
    for label in STATE_LABELS:
        subset = aligned[aligned["regime"] == label]["spy_return"]
        records.append({
            "regime": label,
            "share": len(subset) / total if total > 0 else 0,
            "mean_return_daily": subset.mean() if len(subset) > 0 else np.nan,
            "mean_return_annual": subset.mean() * 252 if len(subset) > 0 else np.nan,
            "volatility_daily": subset.std() if len(subset) > 0 else np.nan,
            "volatility_annual": subset.std() * np.sqrt(252) if len(subset) > 0 else np.nan,
            "n_days": len(subset),
        })

    return pd.DataFrame(records).set_index("regime")


def compute_transition_matrix(
    regime_labels: pd.Series,
) -> pd.DataFrame:
    """
    Compute empirical daily transition matrix from regime labels.

    Parameters
    ----------
    regime_labels : pd.Series
        Daily regime labels.

    Returns
    -------
    pd.DataFrame
        Transition matrix (from_state x to_state).
    """
    labels = regime_labels.dropna()
    transitions = pd.crosstab(
        labels.shift(1).dropna(),
        labels.loc[labels.shift(1).dropna().index],
        normalize="index",
    )
    return transitions
