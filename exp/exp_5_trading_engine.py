"""
exp_5_trading_engine.py
=======================
Experiment 5: Trading Engine, Portfolio Overlay, and Cost/Risk-Control Evaluation.

Tests the daily trading engine with:
  - Z-score signal generation
  - Regime scaling
  - Volatility targeting
  - Transaction costs
  - Circuit breakers
  - Portfolio P&L decomposition
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_prices, compute_log_prices, get_sector_map, get_liquidity_map
from src.pair_selector import PairDiagnostics
from src.portfolio_engine import PortfolioEngine
from src.analytics import compute_full_metrics, compute_yearly_metrics
from src.reporting import (
    plot_cumulative_returns, plot_drawdown, plot_rolling_sharpe,
    plot_regime_returns, plot_yearly_returns, save_figure,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")


def run_exp5(
    annual_pairs: dict,
    regime_labels: pd.Series,
    prices: pd.DataFrame,
    config: dict = None,
) -> dict:
    """
    Run Experiment 5: Trading Engine Evaluation.

    Parameters
    ----------
    annual_pairs : dict
        Year -> list of PairDiagnostics (from exp_3).
    regime_labels : pd.Series
        Daily regime labels (from exp_4).
    prices : pd.DataFrame
        Full adjusted close prices.
    config : dict, optional
        Strategy configuration.

    Returns
    -------
    dict
        Results dictionary.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== Experiment 5: Trading Engine Evaluation ===")

    if config is None:
        config = _default_config()

    # Compute log prices
    log_prices = compute_log_prices(prices)

    # Get liquidity map
    liquidity_map = get_liquidity_map(prices)

    # Initialize portfolio engine
    engine = PortfolioEngine(
        annual_pairs=annual_pairs,
        log_prices=log_prices,
        prices=prices,
        regime_labels=regime_labels,
        liquidity_map=liquidity_map,
        config=config,
    )

    # Run simulation
    logger.info("Running portfolio simulation...")
    portfolio_df = engine.run(
        trading_start="2013-01-01",
        trading_end="2025-12-31",
    )

    # Save portfolio results
    portfolio_df.to_parquet(RESULTS_DIR / "exp5_portfolio_results.parquet")
    portfolio_df.to_csv(RESULTS_DIR / "exp5_portfolio_results.csv")

    # Compute metrics
    spy_returns = prices["SPY"].pct_change().dropna() if "SPY" in prices.columns else None

    gross_metrics = compute_full_metrics(
        portfolio_df["gross_return"],
        benchmark_returns=spy_returns,
    )
    net_metrics = compute_full_metrics(
        portfolio_df["net_return"],
        benchmark_returns=spy_returns,
    )

    yearly_metrics = compute_yearly_metrics(
        portfolio_df["net_return"],
        benchmark_returns=spy_returns,
    )

    # Print results
    _print_results(portfolio_df, gross_metrics, net_metrics, yearly_metrics)

    # Generate plots
    _generate_plots(portfolio_df, spy_returns, yearly_metrics)

    return {
        "portfolio_df": portfolio_df,
        "gross_metrics": gross_metrics,
        "net_metrics": net_metrics,
        "yearly_metrics": yearly_metrics,
    }


def _default_config() -> dict:
    """Default strategy configuration."""
    return {
        "zscore_lookback": 60,
        "entry_threshold": 2.0,
        "exit_threshold": 0.5,
        "stop_threshold": 4.0,
        "signal_convention": "literal",
        "base_leg_weight": 0.10,
        "max_open_pairs": 10,
        "vol_target": 0.10,
        "vol_lookback": 60,
        "vol_scalar_cap": 3.0,
        "regime_application_mode": "scale_all_open_positions",
        "live_weight_scheme": "equal_dollar",
        "entry_priority": "highest_abs_zscore",
        "liquid_cost_bps": 5,
        "illiquid_cost_bps": 15,
        "daily_loss_suspend_threshold": 0.02,
        "drawdown_suspend_threshold": 0.08,
        "drawdown_resume_threshold": 0.04,
        "suspend_mode": "new_entries_only",
    }


def _print_results(
    portfolio_df: pd.DataFrame,
    gross_metrics: dict,
    net_metrics: dict,
    yearly_metrics: pd.DataFrame,
) -> None:
    """Print experiment results."""
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 5 SUMMARY: Trading Engine Results")
    logger.info("=" * 60)

    logger.info("\nGross Performance:")
    logger.info("  Annualized Return: %.2f%%", gross_metrics.get("ann_return", 0) * 100)
    logger.info("  Annualized Volatility: %.2f%%", gross_metrics.get("ann_volatility", 0) * 100)
    logger.info("  Sharpe Ratio: %.3f", gross_metrics.get("sharpe_ratio", 0))
    logger.info("  Max Drawdown: %.2f%%", gross_metrics.get("max_drawdown", 0) * 100)

    logger.info("\nNet Performance (after transaction costs):")
    logger.info("  Annualized Return: %.2f%%", net_metrics.get("ann_return", 0) * 100)
    logger.info("  Annualized Volatility: %.2f%%", net_metrics.get("ann_volatility", 0) * 100)
    logger.info("  Sharpe Ratio: %.3f", net_metrics.get("sharpe_ratio", 0))
    logger.info("  Max Drawdown: %.2f%%", net_metrics.get("max_drawdown", 0) * 100)
    logger.info("  Beta: %.4f", net_metrics.get("beta", 0))

    # Transaction cost drag
    avg_tc_daily = portfolio_df["tc_cost"].mean()
    ann_tc_drag = avg_tc_daily * 252
    logger.info("\nTransaction Cost Analysis:")
    logger.info("  Average daily TC: %.4f%%", avg_tc_daily * 100)
    logger.info("  Annualized TC drag: %.2f%%", ann_tc_drag * 100)
    logger.info("  Paper target: ~2.58%%")

    # Exposure
    avg_exposure = portfolio_df["exposure"].mean()
    logger.info("\nExposure Analysis:")
    logger.info("  Average gross exposure: %.2f%%", avg_exposure * 100)
    logger.info("  Paper target: ~72.3%%")

    logger.info("\nYearly Performance:")
    logger.info(yearly_metrics.to_string())

    logger.info("\nPaper Targets:")
    logger.info("  Net Annualized Return: ~17.35%%")
    logger.info("  Annualized Volatility: ~6.85%%")
    logger.info("  Sharpe Ratio: ~2.53")
    logger.info("  Max Drawdown: ~-5.33%%")
    logger.info("  Beta: ~0.009")


def _generate_plots(
    portfolio_df: pd.DataFrame,
    spy_returns: pd.Series,
    yearly_metrics: pd.DataFrame,
) -> None:
    """Generate trading engine plots."""

    # Cumulative returns
    returns_dict = {"Net Return": portfolio_df["net_return"]}
    if spy_returns is not None:
        spy_aligned = spy_returns.reindex(portfolio_df.index)
        returns_dict["SPY"] = spy_aligned

    plot_cumulative_returns(
        returns_dict=returns_dict,
        title="ARCANA Strategy Cumulative Returns (2013-2025)",
        output_path=str(RESULTS_DIR / "exp5_cumulative_returns.png"),
    )

    # Drawdown
    plot_drawdown(
        returns=portfolio_df["net_return"],
        title="ARCANA Strategy Drawdown",
        output_path=str(RESULTS_DIR / "exp5_drawdown.png"),
    )

    # Rolling Sharpe
    plot_rolling_sharpe(
        returns=portfolio_df["net_return"],
        title="ARCANA Strategy Rolling 1-Year Sharpe",
        output_path=str(RESULTS_DIR / "exp5_rolling_sharpe.png"),
    )

    # Yearly returns
    if not yearly_metrics.empty:
        plot_yearly_returns(
            yearly_metrics=yearly_metrics,
            title="ARCANA Strategy Annual Returns",
            output_path=str(RESULTS_DIR / "exp5_yearly_returns.png"),
        )

    # Regime returns
    if "regime" in portfolio_df.columns:
        plot_regime_returns(
            returns=portfolio_df["net_return"],
            regime_labels=portfolio_df["regime"],
            title="Strategy Return Distribution by Regime",
            output_path=str(RESULTS_DIR / "exp5_regime_returns.png"),
        )

    # Exposure over time
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(portfolio_df.index, portfolio_df["exposure"] * 100, color="steelblue", linewidth=0.8, alpha=0.7)
    ax.axhline(y=portfolio_df["exposure"].mean() * 100, color="red", linestyle="--",
               label=f"Mean: {portfolio_df['exposure'].mean()*100:.1f}%")
    ax.set_title("Portfolio Gross Exposure Over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Gross Exposure (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, str(RESULTS_DIR / "exp5_exposure.png"))

    # Transaction costs over time
    fig, ax = plt.subplots(figsize=(12, 5))
    tc_rolling = portfolio_df["tc_cost"].rolling(window=60).mean() * 252 * 100
    ax.plot(tc_rolling.index, tc_rolling.values, color="orange", linewidth=1.0)
    ax.set_title("Rolling Annualized Transaction Cost Drag (60-day)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized TC Drag (%)")
    ax.grid(True, alpha=0.3)
    save_figure(fig, str(RESULTS_DIR / "exp5_tc_drag.png"))


def _load_and_run_standalone() -> dict:
    """Load cached exp_1 outputs and run exp_5 standalone."""
    import pickle
    from src.data_loader import load_prices

    prices = load_prices(force_refresh=False)

    # Load annual pairs from exp_1 cache
    pairs_cache = DATA_DIR / "exp1_annual_pairs.pkl"
    regime_cache = DATA_DIR / "exp1_regime_labels.pkl"

    if not pairs_cache.exists() or not regime_cache.exists():
        logger.error("Cached exp_1 outputs not found. Run exp_1_core_replication.py first.")
        return {}

    with open(pairs_cache, "rb") as f:
        annual_pairs = pickle.load(f)
    with open(regime_cache, "rb") as f:
        regime_labels = pickle.load(f)

    return run_exp5(annual_pairs=annual_pairs, regime_labels=regime_labels, prices=prices)


if __name__ == "__main__":
    _load_and_run_standalone()
