"""
signal_engine.py
================
Daily z-score signal generation for pairs trading.

For each active pair, computes:
  - Live spread: S_t = log(P_A,t) - h * log(P_B,t)
  - 60-day trailing z-score: Z_t = (S_t - mu_60,t) / sigma_60,t
  - Entry/exit/stop signals based on configured thresholds

AMBIGUITY: Paper says "open long spread when Z > 2" but does not clearly state
the symmetric short rule. LITERAL BRANCH: long spread when Z < -2 (spread is
below its mean), short spread when Z > 2 (spread is above its mean).
This is the standard mean-reversion convention.

Signal convention:
  - 'literal': long spread when Z < -2, short spread when Z > 2
  - 'mean_reversion': same as literal (symmetric)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.pair_selector import PairDiagnostics

logger = logging.getLogger(__name__)

# Signal states
SIGNAL_LONG = 1    # Long spread (long A, short B)
SIGNAL_SHORT = -1  # Short spread (short A, long B)
SIGNAL_FLAT = 0    # No position


def compute_spread_live(
    log_price_a: pd.Series,
    log_price_b: pd.Series,
    hedge_ratio: float,
) -> pd.Series:
    """
    Compute live spread using frozen hedge ratio.

    S_t = log(P_A,t) - h * log(P_B,t)

    Parameters
    ----------
    log_price_a : pd.Series
        Log prices of asset A.
    log_price_b : pd.Series
        Log prices of asset B.
    hedge_ratio : float
        Frozen hedge ratio from formation period.

    Returns
    -------
    pd.Series
        Live spread series.
    """
    spread = log_price_a - hedge_ratio * log_price_b
    return spread


def compute_rolling_zscore(
    spread: pd.Series,
    lookback: int = 60,
) -> pd.Series:
    """
    Compute trailing z-score using only past information.

    Z_t = (S_t - mu_60,t) / sigma_60,t

    Parameters
    ----------
    spread : pd.Series
        Spread series.
    lookback : int
        Rolling window for mean and std computation.

    Returns
    -------
    pd.Series
        Z-score series (NaN for first lookback-1 days).
    """
    mu = spread.rolling(window=lookback, min_periods=lookback).mean()
    sigma = spread.rolling(window=lookback, min_periods=lookback).std()
    zscore = (spread - mu) / sigma
    return zscore


def generate_pair_signals(
    zscore: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 4.0,
    signal_convention: str = "literal",
) -> pd.Series:
    """
    Generate trading signals from z-score series.

    Signal logic (literal paper branch):
    - Open LONG spread when Z_t < -entry_threshold (spread below mean)
    - Open SHORT spread when Z_t > entry_threshold (spread above mean)
    - Close position when |Z_t| < exit_threshold
    - Stop-loss when |Z_t| > stop_threshold

    AMBIGUITY: Paper says "open long spread when Z > 2" which is ambiguous.
    LITERAL BRANCH: We interpret "long spread" as buying the spread when it
    is low (Z < -2) and selling when it is high (Z > 2), which is the
    standard mean-reversion convention.

    Parameters
    ----------
    zscore : pd.Series
        Z-score series.
    entry_threshold : float
        Entry threshold (default 2.0).
    exit_threshold : float
        Exit threshold (default 0.5).
    stop_threshold : float
        Stop-loss threshold (default 4.0).
    signal_convention : str
        'literal' or 'mean_reversion' (both use symmetric logic).

    Returns
    -------
    pd.Series
        Signal series: 1 (long spread), -1 (short spread), 0 (flat).
    """
    signals = pd.Series(SIGNAL_FLAT, index=zscore.index, dtype=int)
    current_position = SIGNAL_FLAT

    for date, z in zscore.items():
        if np.isnan(z):
            signals[date] = SIGNAL_FLAT
            current_position = SIGNAL_FLAT
            continue

        if current_position == SIGNAL_FLAT:
            # Entry logic
            if signal_convention in ("literal", "mean_reversion"):
                if z < -entry_threshold:
                    current_position = SIGNAL_LONG
                elif z > entry_threshold:
                    current_position = SIGNAL_SHORT
        else:
            # Exit/stop logic
            if abs(z) < exit_threshold:
                current_position = SIGNAL_FLAT
            elif abs(z) > stop_threshold:
                current_position = SIGNAL_FLAT
            # Otherwise maintain position

        signals[date] = current_position

    return signals


def generate_all_pair_signals(
    log_prices: pd.DataFrame,
    annual_pairs: dict[int, list[PairDiagnostics]],
    trading_dates: pd.DatetimeIndex,
    zscore_lookback: int = 60,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 4.0,
    signal_convention: str = "literal",
) -> dict[tuple[str, str, int], pd.Series]:
    """
    Generate signals for all active pairs across all trading years.

    Parameters
    ----------
    log_prices : pd.DataFrame
        Full log price history.
    annual_pairs : dict
        Year -> list of PairDiagnostics.
    trading_dates : pd.DatetimeIndex
        All trading dates.
    zscore_lookback : int
        Z-score rolling window.
    entry_threshold : float
        Entry threshold.
    exit_threshold : float
        Exit threshold.
    stop_threshold : float
        Stop-loss threshold.
    signal_convention : str
        Signal convention.

    Returns
    -------
    dict
        (ticker_a, ticker_b, year) -> signal series.
    """
    all_signals: dict[tuple[str, str, int], pd.Series] = {}

    for year, pairs in annual_pairs.items():
        # Trading window for this year
        year_start = pd.Timestamp(f"{year}-01-01")
        year_end = pd.Timestamp(f"{year}-12-31")
        year_dates = trading_dates[(trading_dates >= year_start) & (trading_dates <= year_end)]

        if len(year_dates) == 0:
            continue

        # We need some lookback before the trading year for z-score computation
        lookback_start = year_start - pd.Timedelta(days=zscore_lookback * 2)
        extended_dates = trading_dates[
            (trading_dates >= lookback_start) & (trading_dates <= year_end)
        ]

        for pair_diag in pairs:
            a, b = pair_diag.ticker_a, pair_diag.ticker_b
            h = pair_diag.hedge_ratio

            if a not in log_prices.columns or b not in log_prices.columns:
                logger.warning("Missing price data for pair (%s, %s)", a, b)
                continue

            # Get extended price series for z-score lookback
            log_a = log_prices[a].reindex(extended_dates)
            log_b = log_prices[b].reindex(extended_dates)

            # Compute spread
            spread = compute_spread_live(log_a, log_b, h)

            # Compute z-score
            zscore = compute_rolling_zscore(spread, lookback=zscore_lookback)

            # Generate signals (only for trading year dates)
            signals = generate_pair_signals(
                zscore,
                entry_threshold=entry_threshold,
                exit_threshold=exit_threshold,
                stop_threshold=stop_threshold,
                signal_convention=signal_convention,
            )

            # Restrict to trading year
            signals_year = signals.reindex(year_dates)
            zscore_year = zscore.reindex(year_dates)

            all_signals[(a, b, year)] = signals_year

    return all_signals


def compute_pair_spreads_and_zscores(
    log_prices: pd.DataFrame,
    annual_pairs: dict[int, list[PairDiagnostics]],
    trading_dates: pd.DatetimeIndex,
    zscore_lookback: int = 60,
) -> tuple[dict, dict]:
    """
    Compute spreads and z-scores for all active pairs.

    Parameters
    ----------
    log_prices : pd.DataFrame
        Full log price history.
    annual_pairs : dict
        Year -> list of PairDiagnostics.
    trading_dates : pd.DatetimeIndex
        All trading dates.
    zscore_lookback : int
        Z-score rolling window.

    Returns
    -------
    tuple
        (spreads_dict, zscores_dict) both keyed by (ticker_a, ticker_b, year).
    """
    spreads: dict[tuple, pd.Series] = {}
    zscores: dict[tuple, pd.Series] = {}

    for year, pairs in annual_pairs.items():
        year_start = pd.Timestamp(f"{year}-01-01")
        year_end = pd.Timestamp(f"{year}-12-31")

        lookback_start = year_start - pd.Timedelta(days=zscore_lookback * 2)
        extended_dates = trading_dates[
            (trading_dates >= lookback_start) & (trading_dates <= year_end)
        ]
        year_dates = trading_dates[(trading_dates >= year_start) & (trading_dates <= year_end)]

        for pair_diag in pairs:
            a, b = pair_diag.ticker_a, pair_diag.ticker_b
            h = pair_diag.hedge_ratio

            if a not in log_prices.columns or b not in log_prices.columns:
                continue

            log_a = log_prices[a].reindex(extended_dates)
            log_b = log_prices[b].reindex(extended_dates)

            spread = compute_spread_live(log_a, log_b, h)
            zscore = compute_rolling_zscore(spread, lookback=zscore_lookback)

            spreads[(a, b, year)] = spread.reindex(year_dates)
            zscores[(a, b, year)] = zscore.reindex(year_dates)

    return spreads, zscores
