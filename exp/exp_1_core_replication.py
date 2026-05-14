"""
exp_1_core_replication.py
=========================
Experiment 1: Core Literal Replication of the ARCANA Strategy.

Full pipeline:
  1. Load data (S&P 100 + SPY, 2010-2025)
  2. Annual pair selection (rolling 3-year cointegration, 2013-2025)
  3. HMM regime classification (3-state, full-sample)
  4. Daily trading simulation (z-score signals, regime scaling, vol targeting)
  5. Performance evaluation (metrics, statistical tests, IS/OOS)
  6. Results reporting

AMBIGUITY BRANCH: Literal paper branch (10 pairs, symmetric signals,
full-sample HMM, Crisis zeros all positions, equal-dollar weighting).
"""

import logging
import sys
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import (
    load_prices, compute_log_prices, get_sector_map, get_liquidity_map,
)
from src.pair_selector import run_annual_pair_selection, diagnostics_to_dataframe
from src.hmm_regime import build_regime_series, compute_regime_diagnostics, compute_transition_matrix
from src.portfolio_engine import PortfolioEngine
from src.analytics import (
    compute_full_metrics, compute_yearly_metrics,
    compute_is_oos_comparison, compute_regime_conditional_metrics,
)
from src.reporting import (
    plot_cumulative_returns, plot_drawdown, plot_rolling_sharpe,
    plot_regime_returns, plot_yearly_returns, plot_regime_timeline,
    format_metrics_table, generate_reproducibility_report, save_figure,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/exp1_run.log"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")
TRADING_YEARS = list(range(2013, 2026))


def load_config(config_path: str = "config.yaml") -> dict:
    """Load strategy configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_exp1(
    force_refresh: bool = False,
    config_path: str = "config.yaml",
) -> dict:
    """
    Run Experiment 1: Core Literal Replication.

    Parameters
    ----------
    force_refresh : bool
        Force re-download of price data.
    config_path : str
        Path to configuration file.

    Returns
    -------
    dict
        Full results dictionary.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("ARCANA STRATEGY - CORE LITERAL REPLICATION")
    logger.info("=" * 70)

    # Load config
    config = load_config(config_path)
    logger.info("Configuration loaded from %s", config_path)

    # Generate reproducibility report
    generate_reproducibility_report(config, str(RESULTS_DIR / "reproducibility_report.md"))

    # ─── Step 1: Load Data ────────────────────────────────────────────────────
    logger.info("\n--- Step 1: Loading Data ---")
    prices = load_prices(
        start_date="2010-01-01",
        end_date="2025-12-31",
        cache_dir=str(DATA_DIR),
        force_refresh=force_refresh,
    )
    logger.info("Loaded prices: %d dates x %d tickers", len(prices), len(prices.columns))
    logger.info("Date range: %s to %s", prices.index[0].date(), prices.index[-1].date())

    # Compute log prices
    log_prices = compute_log_prices(prices)

    # Get sector map and liquidity map
    sector_map = get_sector_map()
    liquidity_map = get_liquidity_map(prices)

    # SPY data
    spy_prices = prices["SPY"].dropna()
    spy_returns = spy_prices.pct_change().dropna()

    # ─── Step 2: Annual Pair Selection ────────────────────────────────────────
    logger.info("\n--- Step 2: Annual Pair Selection ---")
    n_pairs = config["pair_selection"]["selected_pairs_per_year"]
    logger.info("Selecting top %d pairs per year", n_pairs)

    annual_selected, full_diagnostics = run_annual_pair_selection(
        log_prices=log_prices,
        trading_years=TRADING_YEARS,
        sector_map=sector_map,
        n_pairs=n_pairs,
        window_years=config["pair_selection"]["formation_window_years"],
        adf_significance=config["pair_selection"]["adf_significance_level"],
        half_life_min=config["pair_selection"]["half_life_min"],
        half_life_max=config["pair_selection"]["half_life_max"],
        ar1_r2_min=config["pair_selection"]["ar1_r2_min"],
    )

    # Save pair selection results
    selected_df = diagnostics_to_dataframe(annual_selected)
    if not selected_df.empty:
        selected_df.to_parquet(RESULTS_DIR / "exp1_selected_pairs.parquet")
        selected_df.to_csv(RESULTS_DIR / "exp1_selected_pairs.csv", index=False)
        logger.info("Saved selected pairs: %d pair-years", len(selected_df))

    # Save annual_selected as pickle for downstream experiments
    import pickle
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "exp1_annual_pairs.pkl", "wb") as f:
        pickle.dump(annual_selected, f)

    if not full_diagnostics.empty:
        full_diagnostics.to_parquet(RESULTS_DIR / "exp1_full_diagnostics.parquet")

    # Log pair selection summary
    total_pair_years = sum(len(v) for v in annual_selected.values())
    logger.info("Total pair-years selected: %d", total_pair_years)
    for year in TRADING_YEARS:
        n = len(annual_selected.get(year, []))
        logger.info("  %d: %d pairs", year, n)

    # ─── Step 3: HMM Regime Classification ───────────────────────────────────
    logger.info("\n--- Step 3: HMM Regime Classification ---")
    hmm_mode = config["hmm"]["hmm_mode"]
    logger.info("HMM mode: %s", hmm_mode)

    regime_labels, posteriors, hmm_model, label_map = build_regime_series(
        spy_prices=spy_prices,
        return_weight=config["hmm"]["return_weight"],
        vol_lookback=config["hmm"]["vol_lookback"],
        n_states=config["hmm"]["n_states"],
        covariance_type=config["hmm"]["covariance_type"],
        n_iter=config["hmm"]["n_iter"],
        n_init=config["hmm"]["n_init"],
        random_seed=config["hmm"]["random_seed"],
        hmm_mode=hmm_mode,
    )

    # Save regime labels
    regime_labels.to_csv(RESULTS_DIR / "exp1_regime_labels.csv")
    regime_labels.to_frame().to_parquet(RESULTS_DIR / "exp1_regime_labels.parquet")
    with open(DATA_DIR / "exp1_regime_labels.pkl", "wb") as f:
        pickle.dump(regime_labels, f)

    # Compute regime diagnostics
    regime_diag = compute_regime_diagnostics(regime_labels, spy_returns)
    transition_matrix = compute_transition_matrix(regime_labels)
    regime_diag.to_csv(RESULTS_DIR / "exp1_regime_diagnostics.csv")
    transition_matrix.to_csv(RESULTS_DIR / "exp1_transition_matrix.csv")

    logger.info("Regime diagnostics:")
    logger.info(regime_diag.to_string())
    logger.info("Paper targets: Bull~44.9%%, Neutral~36.2%%, Crisis~18.9%%")

    # ─── Step 4: Portfolio Simulation ─────────────────────────────────────────
    logger.info("\n--- Step 4: Portfolio Simulation ---")

    engine_config = {
        "zscore_lookback": config["signal"]["zscore_lookback"],
        "entry_threshold": config["signal"]["entry_threshold"],
        "exit_threshold": config["signal"]["exit_threshold"],
        "stop_threshold": config["signal"]["stop_threshold"],
        "signal_convention": config["signal"]["signal_convention"],
        "base_leg_weight": config["sizing"]["base_leg_weight"],
        "max_open_pairs": config["sizing"]["max_open_pairs"],
        "vol_target": config["sizing"]["vol_target"],
        "vol_lookback": config["sizing"]["vol_lookback"],
        "vol_scalar_cap": config["sizing"]["vol_scalar_cap"],
        "regime_application_mode": config["sizing"]["regime_application_mode"],
        "live_weight_scheme": config["sizing"]["live_weight_scheme"],
        "entry_priority": config["sizing"]["entry_priority"],
        "liquid_cost_bps": config["costs"]["liquid_cost_bps"],
        "illiquid_cost_bps": config["costs"]["illiquid_cost_bps"],
        "daily_loss_suspend_threshold": config["risk"]["daily_loss_suspend_threshold"],
        "drawdown_suspend_threshold": config["risk"]["drawdown_suspend_threshold"],
        "drawdown_resume_threshold": config["risk"]["drawdown_resume_threshold"],
        "suspend_mode": config["risk"]["suspend_mode"],
    }

    engine = PortfolioEngine(
        annual_pairs=annual_selected,
        log_prices=log_prices,
        prices=prices,
        regime_labels=regime_labels,
        liquidity_map=liquidity_map,
        config=engine_config,
    )

    portfolio_df = engine.run(
        trading_start=config["data"]["trading_start"],
        trading_end=config["data"]["trading_end"],
    )

    # Save portfolio results
    portfolio_df.to_parquet(RESULTS_DIR / "exp1_portfolio_results.parquet")
    portfolio_df.to_csv(RESULTS_DIR / "exp1_portfolio_results.csv")
    logger.info("Portfolio simulation complete: %d trading days", len(portfolio_df))

    # ─── Step 5: Performance Evaluation ──────────────────────────────────────
    logger.info("\n--- Step 5: Performance Evaluation ---")

    spy_returns_aligned = spy_returns.reindex(portfolio_df.index)

    # Full-period metrics
    full_metrics = compute_full_metrics(
        returns=portfolio_df["net_return"],
        benchmark_returns=spy_returns_aligned,
        risk_free_rate=config["analytics"]["risk_free_rate"],
        trading_days=config["analytics"]["trading_days_per_year"],
        newey_west_lags=config["analytics"]["newey_west_lags"],
        ljung_box_lag=config["analytics"]["ljung_box_lag"],
        bootstrap_n=config["analytics"]["bootstrap_n_resamples"],
        bootstrap_seed=config["analytics"]["bootstrap_seed"],
    )

    # Yearly metrics
    yearly_metrics = compute_yearly_metrics(
        returns=portfolio_df["net_return"],
        benchmark_returns=spy_returns_aligned,
    )

    # IS/OOS comparison
    is_oos = compute_is_oos_comparison(
        returns=portfolio_df["net_return"],
        benchmark_returns=spy_returns_aligned,
        is_end=config["data"]["in_sample_end"],
        oos_start=config["data"]["out_of_sample_start"],
    )

    # Regime-conditional metrics
    regime_metrics = compute_regime_conditional_metrics(
        returns=portfolio_df["net_return"],
        regime_labels=portfolio_df["regime"],
    )

    # Save metrics
    metrics_df = format_metrics_table(full_metrics)
    metrics_df.to_csv(RESULTS_DIR / "exp1_full_metrics.csv")
    yearly_metrics.to_csv(RESULTS_DIR / "exp1_yearly_metrics.csv")
    is_oos.to_csv(RESULTS_DIR / "exp1_is_oos_comparison.csv")
    regime_metrics.to_csv(RESULTS_DIR / "exp1_regime_metrics.csv")

    # ─── Step 6: Reporting ────────────────────────────────────────────────────
    logger.info("\n--- Step 6: Generating Reports ---")
    _generate_all_plots(portfolio_df, spy_returns_aligned, regime_labels, yearly_metrics)

    # Print final summary
    _print_final_summary(full_metrics, yearly_metrics, is_oos, regime_metrics, portfolio_df)

    # Save RESULTS.md
    _save_results_md(full_metrics, yearly_metrics, is_oos, regime_metrics, portfolio_df, config)

    logger.info("\n=== Experiment 1 Complete ===")

    return {
        "prices": prices,
        "annual_selected": annual_selected,
        "regime_labels": regime_labels,
        "portfolio_df": portfolio_df,
        "full_metrics": full_metrics,
        "yearly_metrics": yearly_metrics,
        "is_oos": is_oos,
        "regime_metrics": regime_metrics,
    }


def _generate_all_plots(
    portfolio_df: pd.DataFrame,
    spy_returns: pd.Series,
    regime_labels: pd.Series,
    yearly_metrics: pd.DataFrame,
) -> None:
    """Generate all plots for the core replication."""

    # Cumulative returns
    returns_dict = {
        "ARCANA (Net)": portfolio_df["net_return"],
        "ARCANA (Gross)": portfolio_df["gross_return"],
    }
    if spy_returns is not None:
        returns_dict["SPY"] = spy_returns

    plot_cumulative_returns(
        returns_dict=returns_dict,
        title="ARCANA Strategy Cumulative Returns (2013-2025)",
        output_path=str(RESULTS_DIR / "exp1_cumulative_returns.png"),
    )

    # Drawdown
    plot_drawdown(
        returns=portfolio_df["net_return"],
        title="ARCANA Strategy Drawdown (Net)",
        output_path=str(RESULTS_DIR / "exp1_drawdown.png"),
    )

    # Rolling Sharpe
    plot_rolling_sharpe(
        returns=portfolio_df["net_return"],
        title="ARCANA Strategy Rolling 1-Year Sharpe",
        output_path=str(RESULTS_DIR / "exp1_rolling_sharpe.png"),
    )

    # Yearly returns
    if not yearly_metrics.empty:
        plot_yearly_returns(
            yearly_metrics=yearly_metrics,
            title="ARCANA Strategy Annual Returns",
            output_path=str(RESULTS_DIR / "exp1_yearly_returns.png"),
        )

    # Regime returns
    if "regime" in portfolio_df.columns:
        plot_regime_returns(
            returns=portfolio_df["net_return"],
            regime_labels=portfolio_df["regime"],
            title="ARCANA Strategy Return Distribution by Regime",
            output_path=str(RESULTS_DIR / "exp1_regime_returns.png"),
        )

    # Regime timeline with equity curve
    plot_regime_timeline(
        regime_labels=regime_labels,
        returns=portfolio_df["net_return"],
        title="Market Regime Timeline with ARCANA Equity Curve",
        output_path=str(RESULTS_DIR / "exp1_regime_timeline.png"),
    )

    # Exposure and open pairs
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(portfolio_df.index, portfolio_df["exposure"] * 100, color="steelblue", linewidth=0.8)
    axes[0].axhline(y=portfolio_df["exposure"].mean() * 100, color="red", linestyle="--",
                    label=f"Mean: {portfolio_df['exposure'].mean()*100:.1f}%")
    axes[0].set_ylabel("Gross Exposure (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Portfolio Exposure and Open Pairs", fontsize=14, fontweight="bold")

    axes[1].plot(portfolio_df.index, portfolio_df["n_open_pairs"], color="orange", linewidth=0.8)
    axes[1].set_ylabel("Open Pairs")
    axes[1].set_xlabel("Date")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, str(RESULTS_DIR / "exp1_exposure_pairs.png"))


def _print_final_summary(
    full_metrics: dict,
    yearly_metrics: pd.DataFrame,
    is_oos: pd.DataFrame,
    regime_metrics: pd.DataFrame,
    portfolio_df: pd.DataFrame,
) -> None:
    """Print comprehensive final summary."""
    logger.info("\n" + "=" * 70)
    logger.info("FINAL RESULTS: ARCANA Core Literal Replication")
    logger.info("=" * 70)

    logger.info("\n--- Full Period Performance (2013-2025) ---")
    logger.info("  Annualized Return:     %.2f%% (paper: ~17.35%%)",
                full_metrics.get("ann_return", 0) * 100)
    logger.info("  Annualized Volatility: %.2f%% (paper: ~6.85%%)",
                full_metrics.get("ann_volatility", 0) * 100)
    logger.info("  Sharpe Ratio:          %.3f (paper: ~2.53)",
                full_metrics.get("sharpe_ratio", 0))
    logger.info("  Max Drawdown:          %.2f%% (paper: ~-5.33%%)",
                full_metrics.get("max_drawdown", 0) * 100)
    logger.info("  Beta:                  %.4f (paper: ~0.009)",
                full_metrics.get("beta", 0))
    logger.info("  Calmar Ratio:          %.3f",
                full_metrics.get("calmar_ratio", 0))
    logger.info("  Win Rate:              %.2f%%",
                full_metrics.get("win_rate", 0) * 100)

    logger.info("\n--- Statistical Tests ---")
    logger.info("  t-Stat (one-tailed):   %.3f (p=%.4f)",
                full_metrics.get("t_stat", 0), full_metrics.get("t_pval_one_tailed", 1))
    logger.info("  NW t-Stat (5 lags):    %.3f (p=%.4f)",
                full_metrics.get("nw_t_stat", 0), full_metrics.get("nw_pval_one_tailed", 1))
    logger.info("  Lo (2002) z-Stat:      %.3f (p=%.4f)",
                full_metrics.get("lo_z_stat", 0), full_metrics.get("lo_pval_one_tailed", 1))
    logger.info("  Sharpe CI (95%%):       [%.3f, %.3f] (paper: [2.24, 3.39])",
                full_metrics.get("sharpe_ci_lower", 0), full_metrics.get("sharpe_ci_upper", 0))
    logger.info("  Durbin-Watson:         %.4f",
                full_metrics.get("durbin_watson", 0))
    logger.info("  Ljung-Box Q(20):       %.3f (p=%.4f)",
                full_metrics.get("ljung_box_q", 0), full_metrics.get("ljung_box_pval", 1))

    logger.info("\n--- Transaction Costs ---")
    ann_tc = portfolio_df["tc_cost"].mean() * 252
    logger.info("  Annualized TC drag:    %.2f%% (paper: ~2.58%%)", ann_tc * 100)

    logger.info("\n--- Exposure ---")
    avg_exp = portfolio_df["exposure"].mean()
    logger.info("  Average gross exposure: %.2f%% (paper: ~72.3%%)", avg_exp * 100)

    logger.info("\n--- Yearly Performance ---")
    if not yearly_metrics.empty:
        positive_years = (yearly_metrics["ann_return"] > 0).sum()
        total_years = len(yearly_metrics)
        logger.info("  Positive years: %d/%d", positive_years, total_years)
        for year, row in yearly_metrics.iterrows():
            logger.info("  %d: Return=%.2f%%, Sharpe=%.2f, MaxDD=%.2f%%",
                        year,
                        row.get("ann_return", 0) * 100,
                        row.get("sharpe_ratio", 0),
                        row.get("max_drawdown", 0) * 100)

    logger.info("\n--- IS/OOS Comparison ---")
    if not is_oos.empty:
        for col in is_oos.columns:
            is_sharpe = is_oos.loc["sharpe_ratio", col] if "sharpe_ratio" in is_oos.index else "N/A"
            logger.info("  %s Sharpe: %s", col, f"{is_sharpe:.3f}" if isinstance(is_sharpe, float) else is_sharpe)


def _save_results_md(
    full_metrics: dict,
    yearly_metrics: pd.DataFrame,
    is_oos: pd.DataFrame,
    regime_metrics: pd.DataFrame,
    portfolio_df: pd.DataFrame,
    config: dict,
) -> None:
    """Save comprehensive RESULTS.md."""
    ann_tc = portfolio_df["tc_cost"].mean() * 252
    avg_exp = portfolio_df["exposure"].mean()

    lines = [
        "# ARCANA Strategy - Experiment Results",
        "",
        "## Overview",
        "",
        "Core literal replication of the ARCANA Regime-Aware Rolling Cointegration Pairs Strategy.",
        "Full period: January 2013 to December 2025.",
        "",
        "## Implementation Branch",
        "",
        f"- Selected pairs per year: {config['pair_selection']['selected_pairs_per_year']}",
        f"- Signal convention: {config['signal']['signal_convention']}",
        f"- HMM mode: {config['hmm']['hmm_mode']}",
        f"- Regime application: {config['sizing']['regime_application_mode']}",
        f"- Live weight scheme: {config['sizing']['live_weight_scheme']}",
        f"- Circuit breaker mode: {config['risk']['suspend_mode']}",
        "",
        "## Full Period Performance (2013-2025)",
        "",
        "| Metric | Observed | Paper Target |",
        "|--------|----------|--------------|",
        f"| Annualized Return | {full_metrics.get('ann_return', 0)*100:.2f}% | ~17.35% |",
        f"| Annualized Volatility | {full_metrics.get('ann_volatility', 0)*100:.2f}% | ~6.85% |",
        f"| Sharpe Ratio | {full_metrics.get('sharpe_ratio', 0):.3f} | ~2.53 |",
        f"| Max Drawdown | {full_metrics.get('max_drawdown', 0)*100:.2f}% | ~-5.33% |",
        f"| Beta | {full_metrics.get('beta', 0):.4f} | ~0.009 |",
        f"| Calmar Ratio | {full_metrics.get('calmar_ratio', 0):.3f} | N/A |",
        f"| Win Rate | {full_metrics.get('win_rate', 0)*100:.2f}% | N/A |",
        f"| Annualized TC Drag | {ann_tc*100:.2f}% | ~2.58% |",
        f"| Average Gross Exposure | {avg_exp*100:.2f}% | ~72.3% |",
        "",
        "## Statistical Tests",
        "",
        "| Test | Statistic | p-value |",
        "|------|-----------|---------|",
        f"| t-test (one-tailed) | {full_metrics.get('t_stat', 0):.3f} | {full_metrics.get('t_pval_one_tailed', 1):.4f} |",
        f"| Newey-West HAC (5 lags) | {full_metrics.get('nw_t_stat', 0):.3f} | {full_metrics.get('nw_pval_one_tailed', 1):.4f} |",
        f"| Lo (2002) Sharpe test | {full_metrics.get('lo_z_stat', 0):.3f} | {full_metrics.get('lo_pval_one_tailed', 1):.4f} |",
        f"| Durbin-Watson | {full_metrics.get('durbin_watson', 0):.4f} | N/A |",
        f"| Ljung-Box Q(20) | {full_metrics.get('ljung_box_q', 0):.3f} | {full_metrics.get('ljung_box_pval', 1):.4f} |",
        "",
        f"Bootstrap Sharpe CI (95%): [{full_metrics.get('sharpe_ci_lower', 0):.3f}, {full_metrics.get('sharpe_ci_upper', 0):.3f}]",
        "Paper target: [2.24, 3.39]",
        "",
        "## Yearly Performance",
        "",
        "| Year | Ann Return | Sharpe | Max DD |",
        "|------|-----------|--------|--------|",
    ]

    if not yearly_metrics.empty:
        for year, row in yearly_metrics.iterrows():
            lines.append(
                f"| {year} | {row.get('ann_return', 0)*100:.2f}% | "
                f"{row.get('sharpe_ratio', 0):.2f} | "
                f"{row.get('max_drawdown', 0)*100:.2f}% |"
            )

    lines.extend([
        "",
        "## In-Sample vs Out-of-Sample",
        "",
        "| Metric | Full Period | IS (2013-2020) | OOS (2021-2025) |",
        "|--------|-------------|----------------|-----------------|",
    ])

    if not is_oos.empty:
        for metric in ["ann_return", "ann_volatility", "sharpe_ratio", "max_drawdown", "beta"]:
            if metric in is_oos.index:
                row = is_oos.loc[metric]
                vals = []
                for col in is_oos.columns:
                    v = row.get(col, np.nan)
                    if metric in ["ann_return", "ann_volatility", "max_drawdown"]:
                        vals.append(f"{v*100:.2f}%" if not pd.isna(v) else "N/A")
                    else:
                        vals.append(f"{v:.3f}" if not pd.isna(v) else "N/A")
                lines.append(f"| {metric} | {' | '.join(vals)} |")

    lines.extend([
        "",
        "## Regime Diagnostics",
        "",
        "| Regime | Share | Mean Daily Return | Ann Volatility |",
        "|--------|-------|-------------------|----------------|",
    ])

    if regime_metrics is not None and not regime_metrics.empty:
        for regime, row in regime_metrics.iterrows():
            lines.append(
                f"| {regime} | {row.get('share', 0)*100:.1f}% | "
                f"{row.get('mean_daily_return', 0)*100:.4f}% | "
                f"{row.get('ann_volatility', 0)*100:.2f}% |"
            )

    lines.extend([
        "",
        "## Ambiguity Notes",
        "",
        "See `results/reproducibility_report.md` for full ambiguity documentation.",
        "",
        "## Files",
        "",
        "- `exp1_selected_pairs.csv`: Annual selected pairs with diagnostics",
        "- `exp1_regime_labels.csv`: Daily regime labels",
        "- `exp1_portfolio_results.csv`: Daily portfolio P&L",
        "- `exp1_full_metrics.csv`: Full performance metrics table",
        "- `exp1_yearly_metrics.csv`: Annual performance table",
        "- `exp1_is_oos_comparison.csv`: IS/OOS comparison",
        "- `exp1_cumulative_returns.png`: Cumulative return chart",
        "- `exp1_drawdown.png`: Drawdown chart",
        "- `exp1_rolling_sharpe.png`: Rolling Sharpe chart",
        "- `exp1_yearly_returns.png`: Annual returns bar chart",
        "- `exp1_regime_timeline.png`: Regime timeline",
        "",
    ])

    results_md = "\n".join(lines)
    with open(RESULTS_DIR / "RESULTS.md", "w") as f:
        f.write(results_md)
    logger.info("Saved RESULTS.md")


if __name__ == "__main__":
    results = run_exp1(force_refresh=False)
    logger.info("Core replication complete.")
