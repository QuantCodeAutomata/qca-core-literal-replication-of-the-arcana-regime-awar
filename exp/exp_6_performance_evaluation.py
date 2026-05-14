"""
exp_6_performance_evaluation.py
================================
Experiment 6: Performance Evaluation, Statistical Inference, and IS/OOS Analysis.

Takes a daily strategy return series and computes:
  - Full performance metrics
  - Statistical significance tests
  - In-sample (2013-2020) vs out-of-sample (2021-2025) comparison
  - Regime-conditional performance
  - Publication-style tables and figures
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analytics import (
    compute_full_metrics, compute_yearly_metrics,
    compute_is_oos_comparison, compute_regime_conditional_metrics,
)
from src.reporting import (
    plot_cumulative_returns, plot_drawdown, plot_rolling_sharpe,
    plot_regime_returns, plot_yearly_returns, format_metrics_table,
    save_figure,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")


def run_exp6(
    net_returns: pd.Series,
    gross_returns: pd.Series = None,
    spy_returns: pd.Series = None,
    regime_labels: pd.Series = None,
    label: str = "ARCANA",
) -> dict:
    """
    Run Experiment 6: Performance Evaluation.

    Parameters
    ----------
    net_returns : pd.Series
        Daily net return series.
    gross_returns : pd.Series, optional
        Daily gross return series.
    spy_returns : pd.Series, optional
        Daily SPY returns for benchmark comparison.
    regime_labels : pd.Series, optional
        Daily regime labels.
    label : str
        Strategy label for outputs.

    Returns
    -------
    dict
        Results dictionary.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== Experiment 6: Performance Evaluation ===")
    logger.info("Strategy: %s", label)
    logger.info("Sample: %s to %s", net_returns.index[0].date(), net_returns.index[-1].date())
    logger.info("Observations: %d", len(net_returns))

    # Full-period metrics
    logger.info("Computing full-period metrics...")
    full_metrics = compute_full_metrics(
        returns=net_returns,
        benchmark_returns=spy_returns,
        risk_free_rate=0.0,
        trading_days=252,
        newey_west_lags=5,
        ljung_box_lag=20,
        bootstrap_n=10000,
        bootstrap_seed=42,
    )

    # Yearly metrics
    yearly_metrics = compute_yearly_metrics(
        returns=net_returns,
        benchmark_returns=spy_returns,
    )

    # IS/OOS comparison
    is_oos = compute_is_oos_comparison(
        returns=net_returns,
        benchmark_returns=spy_returns,
        is_end="2020-12-31",
        oos_start="2021-01-01",
    )

    # Regime-conditional metrics
    regime_metrics = None
    if regime_labels is not None:
        regime_metrics = compute_regime_conditional_metrics(
            returns=net_returns,
            regime_labels=regime_labels,
        )

    # Save results
    _save_results(full_metrics, yearly_metrics, is_oos, regime_metrics, label)

    # Generate plots
    _generate_plots(net_returns, gross_returns, spy_returns, regime_labels, yearly_metrics, label)

    # Print summary
    _print_summary(full_metrics, yearly_metrics, is_oos, regime_metrics)

    return {
        "full_metrics": full_metrics,
        "yearly_metrics": yearly_metrics,
        "is_oos_comparison": is_oos,
        "regime_metrics": regime_metrics,
    }


def _save_results(
    full_metrics: dict,
    yearly_metrics: pd.DataFrame,
    is_oos: pd.DataFrame,
    regime_metrics: pd.DataFrame,
    label: str,
) -> None:
    """Save all results to files."""
    prefix = label.lower().replace(" ", "_")

    # Full metrics table
    metrics_df = format_metrics_table(full_metrics)
    metrics_df.to_csv(RESULTS_DIR / f"exp6_{prefix}_full_metrics.csv")

    # Yearly metrics
    yearly_metrics.to_csv(RESULTS_DIR / f"exp6_{prefix}_yearly_metrics.csv")

    # IS/OOS comparison
    is_oos.to_csv(RESULTS_DIR / f"exp6_{prefix}_is_oos.csv")

    # Regime metrics
    if regime_metrics is not None:
        regime_metrics.to_csv(RESULTS_DIR / f"exp6_{prefix}_regime_metrics.csv")

    logger.info("Saved results to %s/", RESULTS_DIR)


def _generate_plots(
    net_returns: pd.Series,
    gross_returns: pd.Series,
    spy_returns: pd.Series,
    regime_labels: pd.Series,
    yearly_metrics: pd.DataFrame,
    label: str,
) -> None:
    """Generate all performance plots."""
    prefix = label.lower().replace(" ", "_")

    # Cumulative returns
    returns_dict = {label: net_returns}
    if gross_returns is not None:
        returns_dict[f"{label} (Gross)"] = gross_returns
    if spy_returns is not None:
        spy_aligned = spy_returns.reindex(net_returns.index)
        returns_dict["SPY"] = spy_aligned

    plot_cumulative_returns(
        returns_dict=returns_dict,
        title=f"{label} Cumulative Returns (2013-2025)",
        output_path=str(RESULTS_DIR / f"exp6_{prefix}_cumulative.png"),
    )

    # Drawdown
    plot_drawdown(
        returns=net_returns,
        title=f"{label} Drawdown",
        output_path=str(RESULTS_DIR / f"exp6_{prefix}_drawdown.png"),
    )

    # Rolling Sharpe
    plot_rolling_sharpe(
        returns=net_returns,
        title=f"{label} Rolling 1-Year Sharpe",
        output_path=str(RESULTS_DIR / f"exp6_{prefix}_rolling_sharpe.png"),
    )

    # Yearly returns
    if not yearly_metrics.empty:
        plot_yearly_returns(
            yearly_metrics=yearly_metrics,
            title=f"{label} Annual Returns",
            output_path=str(RESULTS_DIR / f"exp6_{prefix}_yearly_returns.png"),
        )

    # Regime returns
    if regime_labels is not None:
        plot_regime_returns(
            returns=net_returns,
            regime_labels=regime_labels,
            title=f"{label} Return Distribution by Regime",
            output_path=str(RESULTS_DIR / f"exp6_{prefix}_regime_returns.png"),
        )

    # IS/OOS comparison chart
    _plot_is_oos_comparison(net_returns, label, prefix)


def _plot_is_oos_comparison(
    net_returns: pd.Series,
    label: str,
    prefix: str,
) -> None:
    """Plot IS vs OOS cumulative returns."""
    is_returns = net_returns.loc[:"2020-12-31"]
    oos_returns = net_returns.loc["2021-01-01":]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # IS
    cum_is = (1 + is_returns).cumprod() - 1
    axes[0].plot(cum_is.index, cum_is.values * 100, color="steelblue", linewidth=1.5)
    axes[0].set_title(f"In-Sample (2013-2020)\nSharpe: {_quick_sharpe(is_returns):.2f}", fontsize=12)
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Cumulative Return (%)")
    axes[0].grid(True, alpha=0.3)

    # OOS
    cum_oos = (1 + oos_returns).cumprod() - 1
    axes[1].plot(cum_oos.index, cum_oos.values * 100, color="darkorange", linewidth=1.5)
    axes[1].set_title(f"Out-of-Sample (2021-2025)\nSharpe: {_quick_sharpe(oos_returns):.2f}", fontsize=12)
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Cumulative Return (%)")
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"{label}: In-Sample vs Out-of-Sample", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, str(RESULTS_DIR / f"exp6_{prefix}_is_oos.png"))


def _quick_sharpe(returns: pd.Series) -> float:
    """Quick Sharpe ratio computation."""
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(252))


def _print_summary(
    full_metrics: dict,
    yearly_metrics: pd.DataFrame,
    is_oos: pd.DataFrame,
    regime_metrics: pd.DataFrame,
) -> None:
    """Print comprehensive performance summary."""
    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT 6 SUMMARY: Performance Evaluation")
    logger.info("=" * 70)

    logger.info("\n--- Full Period Performance ---")
    logger.info("  Annualized Return:     %.2f%% (target: ~17.35%%)",
                full_metrics.get("ann_return", 0) * 100)
    logger.info("  Annualized Volatility: %.2f%% (target: ~6.85%%)",
                full_metrics.get("ann_volatility", 0) * 100)
    logger.info("  Sharpe Ratio:          %.3f (target: ~2.53)",
                full_metrics.get("sharpe_ratio", 0))
    logger.info("  Max Drawdown:          %.2f%% (target: ~-5.33%%)",
                full_metrics.get("max_drawdown", 0) * 100)
    logger.info("  Beta:                  %.4f (target: ~0.009)",
                full_metrics.get("beta", 0))
    logger.info("  Win Rate:              %.2f%%",
                full_metrics.get("win_rate", 0) * 100)

    logger.info("\n--- Statistical Tests ---")
    logger.info("  t-Stat (one-tailed):   %.3f (p=%.4f)",
                full_metrics.get("t_stat", 0), full_metrics.get("t_pval_one_tailed", 1))
    logger.info("  NW t-Stat (5 lags):    %.3f (p=%.4f)",
                full_metrics.get("nw_t_stat", 0), full_metrics.get("nw_pval_one_tailed", 1))
    logger.info("  Lo (2002) z-Stat:      %.3f (p=%.4f)",
                full_metrics.get("lo_z_stat", 0), full_metrics.get("lo_pval_one_tailed", 1))
    logger.info("  Sharpe CI (95%%):       [%.3f, %.3f] (target: [2.24, 3.39])",
                full_metrics.get("sharpe_ci_lower", 0), full_metrics.get("sharpe_ci_upper", 0))
    logger.info("  Durbin-Watson:         %.4f",
                full_metrics.get("durbin_watson", 0))
    logger.info("  Ljung-Box Q(20):       %.3f (p=%.4f)",
                full_metrics.get("ljung_box_q", 0), full_metrics.get("ljung_box_pval", 1))

    logger.info("\n--- Yearly Performance ---")
    if not yearly_metrics.empty:
        for year, row in yearly_metrics.iterrows():
            logger.info("  %d: Return=%.2f%%, Sharpe=%.2f, MaxDD=%.2f%%",
                        year,
                        row.get("ann_return", 0) * 100,
                        row.get("sharpe_ratio", 0),
                        row.get("max_drawdown", 0) * 100)

    if regime_metrics is not None:
        logger.info("\n--- Regime-Conditional Performance ---")
        logger.info(regime_metrics.to_string())


def _load_and_run_standalone() -> dict:
    """Load cached exp_1 portfolio results and run exp_6 standalone."""
    import pickle
    from pathlib import Path
    from src.data_loader import load_prices

    portfolio_cache = RESULTS_DIR / "exp1_portfolio_results.parquet"
    if not portfolio_cache.exists():
        logger.error("Cached exp_1 portfolio results not found. Run exp_1_core_replication.py first.")
        return {}

    portfolio_df = pd.read_parquet(portfolio_cache)
    prices = load_prices(force_refresh=False)
    spy_returns = prices["SPY"].pct_change().dropna() if "SPY" in prices.columns else None

    regime_cache = Path("data") / "exp1_regime_labels.pkl"
    regime_labels = None
    if regime_cache.exists():
        with open(regime_cache, "rb") as f:
            regime_labels = pickle.load(f)

    return run_exp6(
        net_returns=portfolio_df["net_return"],
        gross_returns=portfolio_df["gross_return"],
        spy_returns=spy_returns,
        regime_labels=regime_labels,
        label="ARCANA",
    )


if __name__ == "__main__":
    _load_and_run_standalone()
