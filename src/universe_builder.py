"""
universe_builder.py
===================
Builds the within-sector candidate pair universe for each formation year.
Enumerates all valid same-sector pairs from the eligible ticker list.
"""

import itertools
import logging
from typing import Optional

import pandas as pd

from src.data_loader import get_sector_map, get_pair_eligible_tickers, EXCLUDED_FROM_PAIRS

logger = logging.getLogger(__name__)


def build_sector_groups(
    tickers: Optional[list[str]] = None,
    sector_map: Optional[dict[str, str]] = None,
) -> dict[str, list[str]]:
    """
    Group eligible tickers by GICS sector.

    Parameters
    ----------
    tickers : list of str, optional
        Subset of tickers to use. If None, uses all pair-eligible tickers.
    sector_map : dict, optional
        Ticker -> sector mapping. If None, uses default SP100 map.

    Returns
    -------
    dict
        Sector -> list of tickers.
    """
    if sector_map is None:
        sector_map = get_sector_map()
    if tickers is None:
        tickers = get_pair_eligible_tickers()

    # Filter to eligible tickers only
    eligible = set(tickers) - EXCLUDED_FROM_PAIRS

    groups: dict[str, list[str]] = {}
    for ticker in sorted(eligible):
        sector = sector_map.get(ticker)
        if sector is None:
            logger.warning("No sector found for %s; skipping.", ticker)
            continue
        groups.setdefault(sector, []).append(ticker)

    return groups


def enumerate_candidate_pairs(
    sector_groups: dict[str, list[str]],
    pair_ordering: str = "alphabetical",
) -> list[tuple[str, str]]:
    """
    Enumerate all within-sector candidate pairs.

    Parameters
    ----------
    sector_groups : dict
        Sector -> list of tickers.
    pair_ordering : str
        'alphabetical' ensures deterministic pair ordering (A < B alphabetically).

    Returns
    -------
    list of (str, str)
        List of candidate pairs (ticker_A, ticker_B) where A < B alphabetically.
    """
    pairs: list[tuple[str, str]] = []
    for sector, tickers in sector_groups.items():
        sorted_tickers = sorted(tickers)
        sector_pairs = list(itertools.combinations(sorted_tickers, 2))
        pairs.extend(sector_pairs)
        logger.debug("Sector %s: %d tickers -> %d pairs", sector, len(sorted_tickers), len(sector_pairs))

    logger.info("Total candidate pairs: %d", len(pairs))
    return pairs


def filter_pairs_by_data_availability(
    pairs: list[tuple[str, str]],
    log_prices: pd.DataFrame,
    min_obs: int = 252,
) -> list[tuple[str, str]]:
    """
    Filter pairs to those where both assets have sufficient valid observations.

    Parameters
    ----------
    pairs : list of (str, str)
        Candidate pairs.
    log_prices : pd.DataFrame
        Log price DataFrame for the formation window.
    min_obs : int
        Minimum number of valid joint observations required.

    Returns
    -------
    list of (str, str)
        Filtered pairs.
    """
    valid_pairs = []
    for a, b in pairs:
        if a not in log_prices.columns or b not in log_prices.columns:
            continue
        joint = log_prices[[a, b]].dropna()
        if len(joint) >= min_obs:
            valid_pairs.append((a, b))
    return valid_pairs


def get_formation_window(
    prices: pd.DataFrame,
    year: int,
    window_years: int = 3,
) -> pd.DataFrame:
    """
    Extract the trailing formation window for a given trading year.

    The formation window is the 3 calendar years ending December 31 of year-1.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history.
    year : int
        Trading year Y (formation window ends Dec 31 of Y-1).
    window_years : int
        Number of trailing years in the formation window.

    Returns
    -------
    pd.DataFrame
        Price data for the formation window.
    """
    end_date = pd.Timestamp(f"{year - 1}-12-31")
    start_date = pd.Timestamp(f"{year - window_years - 1 + 1}-01-01")
    # e.g., for year=2013, window_years=3: start=2010-01-01, end=2012-12-31
    window = prices.loc[start_date:end_date]
    return window


def get_trading_window(
    prices: pd.DataFrame,
    year: int,
) -> pd.DataFrame:
    """
    Extract the trading window for a given year (Jan 1 to Dec 31 of year Y).

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history.
    year : int
        Trading year.

    Returns
    -------
    pd.DataFrame
        Price data for the trading year.
    """
    start_date = pd.Timestamp(f"{year}-01-01")
    end_date = pd.Timestamp(f"{year}-12-31")
    return prices.loc[start_date:end_date]


def build_annual_candidate_pairs(
    prices: pd.DataFrame,
    year: int,
    window_years: int = 3,
    pair_ordering: str = "alphabetical",
    min_obs: int = 252,
    sector_map: Optional[dict[str, str]] = None,
) -> tuple[list[tuple[str, str]], pd.DataFrame]:
    """
    Build the candidate pair list for a given trading year.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history (log prices or raw prices).
    year : int
        Trading year.
    window_years : int
        Formation window length in years.
    pair_ordering : str
        Pair ordering convention.
    min_obs : int
        Minimum joint observations.
    sector_map : dict, optional
        Ticker -> sector mapping.

    Returns
    -------
    tuple
        (candidate_pairs, formation_window_prices)
    """
    formation_prices = get_formation_window(prices, year, window_years)

    # Get available tickers in this window
    available_tickers = [
        t for t in formation_prices.columns
        if t not in EXCLUDED_FROM_PAIRS and formation_prices[t].notna().sum() >= min_obs
    ]

    sector_groups = build_sector_groups(
        tickers=available_tickers,
        sector_map=sector_map,
    )

    all_pairs = enumerate_candidate_pairs(sector_groups, pair_ordering=pair_ordering)
    valid_pairs = filter_pairs_by_data_availability(all_pairs, formation_prices, min_obs=min_obs)

    logger.info(
        "Year %d: %d candidate pairs (%d after data filter)",
        year, len(all_pairs), len(valid_pairs),
    )
    return valid_pairs, formation_prices
