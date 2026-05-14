"""
pair_selector.py
================
Annual pair selection engine implementing:
  1. OLS log-price cointegration regression
  2. ADF residual stationarity test (5% significance)
  3. AR(1)/OU half-life filter [5, 80] trading days
  4. AR(1) R-squared filter > 0.05
  5. Quality score ranking Q = R^2 / half_life
  6. Top-N pair selection

Uses statsmodels for OLS and ADF tests.
# Using statsmodels OLS and adfuller — Context7 confirmed
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


@dataclass
class PairDiagnostics:
    """Stores all diagnostics for a selected pair."""
    ticker_a: str
    ticker_b: str
    sector: str
    year: int
    hedge_ratio: float          # h in log(P_A) = alpha + h * log(P_B) + eps
    intercept: float            # alpha
    adf_stat: float
    adf_pvalue: float
    ar1_phi: float              # AR(1) coefficient
    ar1_intercept: float        # AR(1) intercept c
    half_life: float            # ln(2) / (-ln(phi))
    ar1_r2: float               # AR(1) R-squared
    quality_score: float        # Q = R^2 / half_life
    rank: int = 0
    n_obs: int = 0
    spread_mean: float = 0.0
    spread_std: float = 0.0


def estimate_cointegration_ols(
    log_price_a: pd.Series,
    log_price_b: pd.Series,
) -> tuple[float, float, pd.Series]:
    """
    Estimate OLS cointegration regression:
        log(P_A,t) = alpha + h * log(P_B,t) + epsilon_t

    Parameters
    ----------
    log_price_a : pd.Series
        Log prices of asset A.
    log_price_b : pd.Series
        Log prices of asset B.

    Returns
    -------
    tuple
        (hedge_ratio h, intercept alpha, residuals epsilon_t)
    """
    # Align series
    joint = pd.concat([log_price_a, log_price_b], axis=1).dropna()
    if len(joint) < 30:
        raise ValueError("Insufficient observations for OLS regression.")

    y = joint.iloc[:, 0]
    x = sm.add_constant(joint.iloc[:, 1])
    result = sm.OLS(y, x).fit()

    intercept = result.params.iloc[0]
    hedge_ratio = result.params.iloc[1]
    residuals = result.resid

    return hedge_ratio, intercept, residuals


def run_adf_test(
    residuals: pd.Series,
    max_lags: Optional[int] = None,
    significance_level: float = 0.05,
) -> tuple[float, float, bool]:
    """
    Run ADF test on residuals to test for stationarity.

    Parameters
    ----------
    residuals : pd.Series
        Regression residuals.
    max_lags : int, optional
        Maximum lags for ADF. None = auto (AIC selection).
    significance_level : float
        Significance level for rejection.

    Returns
    -------
    tuple
        (adf_stat, p_value, is_stationary)
    """
    # Using statsmodels adfuller — Context7 confirmed
    adf_kwargs = {"autolag": "AIC"}
    if max_lags is not None:
        adf_kwargs["maxlag"] = max_lags

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = adfuller(residuals.dropna(), **adf_kwargs)

    adf_stat = result[0]
    p_value = result[1]
    is_stationary = p_value < significance_level

    return adf_stat, p_value, is_stationary


def compute_spread(
    log_price_a: pd.Series,
    log_price_b: pd.Series,
    hedge_ratio: float,
    intercept: float = 0.0,
) -> pd.Series:
    """
    Compute the spread series:
        S_t = log(P_A,t) - h * log(P_B,t)

    Note: intercept is NOT subtracted from the spread in the trading engine
    (the z-score normalization handles the mean). The spread is defined as
    the residual from the cointegration regression.

    Parameters
    ----------
    log_price_a : pd.Series
        Log prices of asset A.
    log_price_b : pd.Series
        Log prices of asset B.
    hedge_ratio : float
        Hedge ratio h.
    intercept : float
        Intercept alpha (not subtracted here; z-score handles mean).

    Returns
    -------
    pd.Series
        Spread series S_t.
    """
    spread = log_price_a - hedge_ratio * log_price_b
    return spread


def fit_ar1_model(
    spread: pd.Series,
) -> tuple[float, float, float, float]:
    """
    Fit AR(1) model to spread:
        S_t = c + phi * S_{t-1} + u_t

    Parameters
    ----------
    spread : pd.Series
        Spread series.

    Returns
    -------
    tuple
        (phi, c, r_squared, half_life)
        Returns (nan, nan, nan, nan) if fitting fails.
    """
    s = spread.dropna()
    if len(s) < 10:
        return np.nan, np.nan, np.nan, np.nan

    s_lag = s.shift(1).dropna()
    s_curr = s.loc[s_lag.index]

    x = sm.add_constant(s_lag)
    try:
        result = sm.OLS(s_curr, x).fit()
    except Exception:
        return np.nan, np.nan, np.nan, np.nan

    c = result.params.iloc[0]
    phi = result.params.iloc[1]
    r_squared = result.rsquared

    # Compute half-life: ln(2) / (-ln(phi)) when 0 < phi < 1
    if 0 < phi < 1:
        half_life = np.log(2) / (-np.log(phi))
    else:
        half_life = np.nan

    return phi, c, r_squared, half_life


def compute_quality_score(r_squared: float, half_life: float) -> float:
    """
    Compute quality score Q = R^2 / half_life.

    Higher score = faster mean reversion with better fit.

    Parameters
    ----------
    r_squared : float
        AR(1) R-squared.
    half_life : float
        Mean-reversion half-life in trading days.

    Returns
    -------
    float
        Quality score.
    """
    if np.isnan(half_life) or half_life <= 0:
        return np.nan
    return r_squared / half_life


def screen_single_pair(
    ticker_a: str,
    ticker_b: str,
    log_prices: pd.DataFrame,
    sector: str,
    year: int,
    adf_significance: float = 0.05,
    adf_max_lags: Optional[int] = None,
    half_life_min: float = 5.0,
    half_life_max: float = 80.0,
    ar1_r2_min: float = 0.05,
) -> Optional[PairDiagnostics]:
    """
    Test a single pair for cointegration and OU properties.

    Parameters
    ----------
    ticker_a : str
        First ticker (A in OLS regression).
    ticker_b : str
        Second ticker (B in OLS regression).
    log_prices : pd.DataFrame
        Log price DataFrame for the formation window.
    sector : str
        GICS sector.
    year : int
        Trading year.
    adf_significance : float
        ADF significance level.
    adf_max_lags : int, optional
        ADF max lags.
    half_life_min : float
        Minimum half-life in trading days.
    half_life_max : float
        Maximum half-life in trading days.
    ar1_r2_min : float
        Minimum AR(1) R-squared.

    Returns
    -------
    PairDiagnostics or None
        Diagnostics if pair passes all filters, else None.
    """
    if ticker_a not in log_prices.columns or ticker_b not in log_prices.columns:
        return None

    log_a = log_prices[ticker_a].dropna()
    log_b = log_prices[ticker_b].dropna()

    # Align
    joint = pd.concat([log_a, log_b], axis=1).dropna()
    if len(joint) < 60:
        return None

    log_a_aligned = joint.iloc[:, 0]
    log_b_aligned = joint.iloc[:, 1]

    # Step 1: OLS cointegration regression
    try:
        hedge_ratio, intercept, residuals = estimate_cointegration_ols(log_a_aligned, log_b_aligned)
    except ValueError:
        return None

    # Step 2: ADF test on residuals
    adf_stat, adf_pvalue, is_stationary = run_adf_test(
        residuals, max_lags=adf_max_lags, significance_level=adf_significance
    )
    if not is_stationary:
        return None

    # Step 3: Compute spread and fit AR(1)
    spread = compute_spread(log_a_aligned, log_b_aligned, hedge_ratio)
    phi, c, r_squared, half_life = fit_ar1_model(spread)

    # Step 4: Apply OU filters
    if np.isnan(half_life) or np.isnan(r_squared):
        return None
    if not (half_life_min <= half_life <= half_life_max):
        return None
    if r_squared <= ar1_r2_min:
        return None

    # Step 5: Compute quality score
    quality_score = compute_quality_score(r_squared, half_life)
    if np.isnan(quality_score):
        return None

    return PairDiagnostics(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        sector=sector,
        year=year,
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        adf_stat=adf_stat,
        adf_pvalue=adf_pvalue,
        ar1_phi=phi,
        ar1_intercept=c,
        half_life=half_life,
        ar1_r2=r_squared,
        quality_score=quality_score,
        n_obs=len(joint),
        spread_mean=float(spread.mean()),
        spread_std=float(spread.std()),
    )


def select_annual_pairs(
    year: int,
    log_prices: pd.DataFrame,
    candidate_pairs: list[tuple[str, str]],
    sector_map: dict[str, str],
    n_pairs: int = 10,
    adf_significance: float = 0.05,
    adf_max_lags: Optional[int] = None,
    half_life_min: float = 5.0,
    half_life_max: float = 80.0,
    ar1_r2_min: float = 0.05,
) -> tuple[list[PairDiagnostics], pd.DataFrame]:
    """
    Run the full annual pair selection pipeline for a given year.

    Parameters
    ----------
    year : int
        Trading year.
    log_prices : pd.DataFrame
        Log prices for the formation window.
    candidate_pairs : list of (str, str)
        Candidate pairs to test.
    sector_map : dict
        Ticker -> sector mapping.
    n_pairs : int
        Number of top pairs to select.
    adf_significance : float
        ADF significance level.
    adf_max_lags : int, optional
        ADF max lags.
    half_life_min : float
        Minimum half-life.
    half_life_max : float
        Maximum half-life.
    ar1_r2_min : float
        Minimum AR(1) R-squared.

    Returns
    -------
    tuple
        (selected_pairs_diagnostics, diagnostics_dataframe)
    """
    logger.info("Year %d: testing %d candidate pairs", year, len(candidate_pairs))

    passing_pairs: list[PairDiagnostics] = []
    n_tested = 0
    n_cointegrated = 0
    n_ou_passed = 0

    for ticker_a, ticker_b in candidate_pairs:
        n_tested += 1
        sector = sector_map.get(ticker_a, "Unknown")

        diag = screen_single_pair(
            ticker_a=ticker_a,
            ticker_b=ticker_b,
            log_prices=log_prices,
            sector=sector,
            year=year,
            adf_significance=adf_significance,
            adf_max_lags=adf_max_lags,
            half_life_min=half_life_min,
            half_life_max=half_life_max,
            ar1_r2_min=ar1_r2_min,
        )

        if diag is not None:
            n_cointegrated += 1
            n_ou_passed += 1
            passing_pairs.append(diag)

    logger.info(
        "Year %d: %d tested, %d cointegrated+OU passed",
        year, n_tested, n_ou_passed,
    )

    # Rank by quality score (descending)
    passing_pairs.sort(key=lambda d: d.quality_score, reverse=True)
    for rank, diag in enumerate(passing_pairs, start=1):
        diag.rank = rank

    # Select top N
    selected = passing_pairs[:n_pairs]

    # Build diagnostics DataFrame
    if passing_pairs:
        records = []
        for d in passing_pairs:
            records.append({
                "year": d.year,
                "ticker_a": d.ticker_a,
                "ticker_b": d.ticker_b,
                "sector": d.sector,
                "hedge_ratio": d.hedge_ratio,
                "intercept": d.intercept,
                "adf_stat": d.adf_stat,
                "adf_pvalue": d.adf_pvalue,
                "ar1_phi": d.ar1_phi,
                "half_life": d.half_life,
                "ar1_r2": d.ar1_r2,
                "quality_score": d.quality_score,
                "rank": d.rank,
                "selected": d.rank <= n_pairs,
                "n_obs": d.n_obs,
                "spread_mean": d.spread_mean,
                "spread_std": d.spread_std,
            })
        diag_df = pd.DataFrame(records)
    else:
        diag_df = pd.DataFrame()

    logger.info("Year %d: selected %d pairs", year, len(selected))
    return selected, diag_df


def run_annual_pair_selection(
    log_prices: pd.DataFrame,
    trading_years: list[int],
    sector_map: dict[str, str],
    n_pairs: int = 10,
    window_years: int = 3,
    adf_significance: float = 0.05,
    adf_max_lags: Optional[int] = None,
    half_life_min: float = 5.0,
    half_life_max: float = 80.0,
    ar1_r2_min: float = 0.05,
) -> tuple[dict[int, list[PairDiagnostics]], pd.DataFrame]:
    """
    Run annual pair selection for all trading years.

    Parameters
    ----------
    log_prices : pd.DataFrame
        Full log price history.
    trading_years : list of int
        Years to run selection for (e.g., 2013-2025).
    sector_map : dict
        Ticker -> sector mapping.
    n_pairs : int
        Number of pairs to select per year.
    window_years : int
        Formation window length in years.
    adf_significance : float
        ADF significance level.
    adf_max_lags : int, optional
        ADF max lags.
    half_life_min : float
        Minimum half-life.
    half_life_max : float
        Maximum half-life.
    ar1_r2_min : float
        Minimum AR(1) R-squared.

    Returns
    -------
    tuple
        (annual_selected_pairs dict, full_diagnostics DataFrame)
    """
    from src.universe_builder import build_annual_candidate_pairs, get_formation_window
    from src.data_loader import get_sector_map

    annual_selected: dict[int, list[PairDiagnostics]] = {}
    all_diagnostics: list[pd.DataFrame] = []

    for year in trading_years:
        logger.info("=== Processing year %d ===", year)

        # Get formation window log prices
        formation_log_prices = get_formation_window(log_prices, year, window_years)

        # Build candidate pairs
        from src.universe_builder import build_sector_groups, enumerate_candidate_pairs, filter_pairs_by_data_availability
        available_tickers = [
            t for t in formation_log_prices.columns
            if t not in {"SPY", "AMT"} and formation_log_prices[t].notna().sum() >= 252
        ]
        sector_groups = build_sector_groups(tickers=available_tickers, sector_map=sector_map)
        candidate_pairs = enumerate_candidate_pairs(sector_groups)
        candidate_pairs = filter_pairs_by_data_availability(candidate_pairs, formation_log_prices)

        # Run pair selection
        selected, diag_df = select_annual_pairs(
            year=year,
            log_prices=formation_log_prices,
            candidate_pairs=candidate_pairs,
            sector_map=sector_map,
            n_pairs=n_pairs,
            adf_significance=adf_significance,
            adf_max_lags=adf_max_lags,
            half_life_min=half_life_min,
            half_life_max=half_life_max,
            ar1_r2_min=ar1_r2_min,
        )

        annual_selected[year] = selected
        if not diag_df.empty:
            all_diagnostics.append(diag_df)

    full_diagnostics = pd.concat(all_diagnostics, ignore_index=True) if all_diagnostics else pd.DataFrame()
    return annual_selected, full_diagnostics


def diagnostics_to_dataframe(annual_selected: dict[int, list[PairDiagnostics]]) -> pd.DataFrame:
    """
    Convert annual selected pairs dict to a flat DataFrame.

    Parameters
    ----------
    annual_selected : dict
        Year -> list of PairDiagnostics.

    Returns
    -------
    pd.DataFrame
        Flat DataFrame of selected pairs.
    """
    records = []
    for year, pairs in annual_selected.items():
        for d in pairs:
            records.append({
                "year": year,
                "ticker_a": d.ticker_a,
                "ticker_b": d.ticker_b,
                "sector": d.sector,
                "hedge_ratio": d.hedge_ratio,
                "intercept": d.intercept,
                "adf_stat": d.adf_stat,
                "adf_pvalue": d.adf_pvalue,
                "ar1_phi": d.ar1_phi,
                "half_life": d.half_life,
                "ar1_r2": d.ar1_r2,
                "quality_score": d.quality_score,
                "rank": d.rank,
            })
    return pd.DataFrame(records)
