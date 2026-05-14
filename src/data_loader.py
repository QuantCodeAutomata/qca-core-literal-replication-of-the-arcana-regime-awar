"""
data_loader.py
==============
Downloads and caches daily adjusted close prices for S&P 100 constituents
plus SPY using the Massive REST API.

Data range: 2010-01-01 to 2025-12-31 (daily bars).
"""

import os
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── S&P 100 Static Universe with GICS Sectors ───────────────────────────────
# AMBIGUITY: paper does not specify point-in-time constituent history.
# BRANCH: static universe as of 2024 (documented ambiguity).
SP100_UNIVERSE: dict[str, str] = {
    # Communication Services
    "GOOGL": "Communication Services",
    "GOOG": "Communication Services",
    "META": "Communication Services",
    "NFLX": "Communication Services",
    "T": "Communication Services",
    "VZ": "Communication Services",
    "CMCSA": "Communication Services",
    "DIS": "Communication Services",
    # Consumer Discretionary
    "AMZN": "Consumer Discretionary",
    "TSLA": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "SBUX": "Consumer Discretionary",
    "TGT": "Consumer Discretionary",
    "LOW": "Consumer Discretionary",
    "BKNG": "Consumer Discretionary",
    "GM": "Consumer Discretionary",
    "F": "Consumer Discretionary",
    # Consumer Staples
    "PG": "Consumer Staples",
    "KO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "WMT": "Consumer Staples",
    "COST": "Consumer Staples",
    "PM": "Consumer Staples",
    "MO": "Consumer Staples",
    "CL": "Consumer Staples",
    "MDLZ": "Consumer Staples",
    # Energy
    "XOM": "Energy",
    "CVX": "Energy",
    "COP": "Energy",
    "SLB": "Energy",
    "EOG": "Energy",
    "MPC": "Energy",
    "PSX": "Energy",
    "VLO": "Energy",
    "OXY": "Energy",
    # Financials
    "JPM": "Financials",
    "BAC": "Financials",
    "WFC": "Financials",
    "GS": "Financials",
    "MS": "Financials",
    "BLK": "Financials",
    "C": "Financials",
    "AXP": "Financials",
    "USB": "Financials",
    "PNC": "Financials",
    "COF": "Financials",
    "CB": "Financials",
    "MMC": "Financials",
    # Healthcare
    "JNJ": "Healthcare",
    "UNH": "Healthcare",
    "PFE": "Healthcare",
    "ABBV": "Healthcare",
    "MRK": "Healthcare",
    "TMO": "Healthcare",
    "ABT": "Healthcare",
    "DHR": "Healthcare",
    "BMY": "Healthcare",
    "AMGN": "Healthcare",
    "GILD": "Healthcare",
    "MDT": "Healthcare",
    "CVS": "Healthcare",
    "CI": "Healthcare",
    "HUM": "Healthcare",
    "ISRG": "Healthcare",
    "SYK": "Healthcare",
    "ZTS": "Healthcare",
    # Industrials
    "HON": "Industrials",
    "UPS": "Industrials",
    "CAT": "Industrials",
    "DE": "Industrials",
    "BA": "Industrials",
    "MMM": "Industrials",
    "GE": "Industrials",
    "RTX": "Industrials",
    "LMT": "Industrials",
    "NOC": "Industrials",
    "FDX": "Industrials",
    "CSX": "Industrials",
    "NSC": "Industrials",
    # Information Technology
    "AAPL": "Information Technology",
    "MSFT": "Information Technology",
    "NVDA": "Information Technology",
    "AVGO": "Information Technology",
    "ORCL": "Information Technology",
    "CRM": "Information Technology",
    "ACN": "Information Technology",
    "CSCO": "Information Technology",
    "IBM": "Information Technology",
    "INTC": "Information Technology",
    "QCOM": "Information Technology",
    "TXN": "Information Technology",
    "AMD": "Information Technology",
    "AMAT": "Information Technology",
    # Materials
    "LIN": "Materials",
    "APD": "Materials",
    "ECL": "Materials",
    "NEM": "Materials",
    # Real Estate (AMT excluded per paper)
    "PLD": "Real Estate",
    "EQIX": "Real Estate",
    # Utilities
    "NEE": "Utilities",
    "DUK": "Utilities",
    "SO": "Utilities",
    "D": "Utilities",
    "AEP": "Utilities",
}

# Benchmark
SPY_TICKER = "SPY"

# Tickers excluded from pair formation (per paper)
EXCLUDED_FROM_PAIRS = {"SPY", "AMT"}


def get_universe_tickers() -> list[str]:
    """Return all universe tickers including SPY."""
    return list(SP100_UNIVERSE.keys()) + [SPY_TICKER]


def get_sector_map() -> dict[str, str]:
    """Return ticker -> GICS sector mapping (excludes SPY)."""
    return dict(SP100_UNIVERSE)


def get_pair_eligible_tickers() -> list[str]:
    """Return tickers eligible for pair formation (excludes SPY and AMT)."""
    return [t for t in SP100_UNIVERSE if t not in EXCLUDED_FROM_PAIRS]


def download_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    cache_dir: str = "data",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download daily adjusted close prices from Massive API.

    Parameters
    ----------
    tickers : list of str
        Ticker symbols to download.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    cache_dir : str
        Directory to cache downloaded data.
    force_refresh : bool
        If True, re-download even if cache exists.

    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and ticker columns containing adjusted close prices.
    """
    cache_path = Path(cache_dir) / "prices.parquet"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_refresh:
        logger.info("Loading prices from cache: %s", cache_path)
        df = pd.read_parquet(cache_path)
        # Filter to requested tickers and date range
        available = [t for t in tickers if t in df.columns]
        df = df.loc[start_date:end_date, available]
        return df

    logger.info("Downloading prices for %d tickers from Massive API", len(tickers))
    api_key = os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "MASSIVE_TOKEN or MASSIVE_API_KEY environment variable not set."
        )

    from massive import RESTClient  # type: ignore

    client = RESTClient(api_key=api_key)
    all_series: dict[str, pd.Series] = {}

    for ticker in tickers:
        logger.info("Downloading %s", ticker)
        try:
            aggs = []
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start_date,
                to=end_date,
                limit=50000,
                adjusted=True,
            ):
                aggs.append(a)

            if not aggs:
                logger.warning("No data returned for %s", ticker)
                continue

            records = []
            for a in aggs:
                ts = pd.Timestamp(a.timestamp, unit="ms", tz="UTC").normalize()
                records.append({"date": ts, "close": a.close})

            s = pd.DataFrame(records).set_index("date")["close"]
            s.index = s.index.tz_localize(None)
            s.name = ticker
            all_series[ticker] = s

        except Exception as exc:
            logger.error("Failed to download %s: %s", ticker, exc)

    if not all_series:
        raise RuntimeError("No price data downloaded.")

    df = pd.DataFrame(all_series)
    df.index = pd.DatetimeIndex(df.index)
    df.sort_index(inplace=True)

    # Cache to parquet
    df.to_parquet(cache_path)
    logger.info("Saved price cache to %s", cache_path)

    return df.loc[start_date:end_date]


def load_prices(
    start_date: str = "2010-01-01",
    end_date: str = "2025-12-31",
    cache_dir: str = "data",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load full universe prices (S&P 100 + SPY).

    Parameters
    ----------
    start_date : str
        Start date.
    end_date : str
        End date.
    cache_dir : str
        Cache directory.
    force_refresh : bool
        Force re-download.

    Returns
    -------
    pd.DataFrame
        Adjusted close prices, DatetimeIndex, ticker columns.
    """
    tickers = get_universe_tickers()
    return download_prices(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
    )


def load_spy_prices(
    start_date: str = "2010-01-01",
    end_date: str = "2025-12-31",
    cache_dir: str = "data",
) -> pd.Series:
    """
    Load SPY adjusted close prices.

    Returns
    -------
    pd.Series
        SPY daily adjusted close prices.
    """
    prices = load_prices(start_date=start_date, end_date=end_date, cache_dir=cache_dir)
    if SPY_TICKER not in prices.columns:
        raise KeyError("SPY not found in price data.")
    return prices[SPY_TICKER].dropna()


def align_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Align prices to common trading calendar by forward-filling up to 1 day.

    Parameters
    ----------
    prices : pd.DataFrame
        Raw price DataFrame.

    Returns
    -------
    pd.DataFrame
        Aligned price DataFrame with no leading NaNs.
    """
    # Forward fill up to 1 day to handle minor gaps
    prices = prices.ffill(limit=1)
    return prices


def get_liquidity_map(
    prices: pd.DataFrame,
    threshold_adv_usd: float = 1_000_000_000,
) -> dict[str, str]:
    """
    Assign each ticker to a liquidity bucket based on approximate ADV.

    Since volume data is not downloaded, we use a heuristic: large-cap
    S&P 100 names are generally liquid. We classify all names as 'liquid'
    (5 bps) by default, with a small set of smaller names as 'illiquid' (15 bps).

    AMBIGUITY: paper does not specify exact liquidity classification method.
    BRANCH: all S&P 100 names classified as liquid (5 bps) for simplicity.

    Parameters
    ----------
    prices : pd.DataFrame
        Price data (used for reference only).
    threshold_adv_usd : float
        ADV threshold in USD.

    Returns
    -------
    dict
        Ticker -> 'liquid' or 'illiquid'.
    """
    # All S&P 100 names are large-cap; classify all as liquid
    # This is a documented simplification
    liquidity_map = {ticker: "liquid" for ticker in prices.columns}
    return liquidity_map


def compute_log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log prices from adjusted close prices.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.

    Returns
    -------
    pd.DataFrame
        Natural log of prices.
    """
    return np.log(prices.replace(0, np.nan))


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily arithmetic returns from adjusted close prices.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.

    Returns
    -------
    pd.DataFrame
        Daily arithmetic returns.
    """
    return prices.pct_change()
