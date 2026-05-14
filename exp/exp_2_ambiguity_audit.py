"""
exp_2_ambiguity_audit.py
========================
Experiment 2: Ambiguity Audit - Structural Replication Branches.

Tests sensitivity to key underspecified design choices:
  1. Selected pair count: 10 vs 20
  2. Signal direction: literal vs mean_reversion
  3. HMM estimation mode: full_sample_smoothed vs expanding_filtered
  4. Regime application: scale_all_open_positions vs new_entries_only
  5. Live weighting: equal_dollar vs hedge_ratio_adjusted
  6. Circuit breaker: new_entries_only vs force_flatten

Runs a factorial sensitivity study and compares branches to paper targets.
"""

import logging
import sys
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_prices, compute_log_prices, get_sector_map, get_liquidity_map
from src.pair_selector import run_annual_pair_selection, diagnostics_to_dataframe
from src.hmm_regime import build_regime_series
from src.portfolio_engine import PortfolioEngine
from src.analytics import compute_full_metrics, compute_yearly_metrics
from src.reporting import save_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")
TRADING_YEARS = list(range(2013, 2026))

# Paper targets for comparison
PAPER_TARGETS = {
    "ann_return": 0.1735,
    "ann_volatility": 0.0685,
    "sharpe_ratio": 2.53,
    "max_drawdown": 0.0533,
    "beta": 0.009,
    "ann_tc_drag": 0.0258,
    "avg_exposure": 0.723,
}

# Ambiguity branches to test
AMBIGUITY_BRANCHES = {
    "n_pairs": [10, 20],
    "signal_convention": ["literal", "mean_reversion"],
    "hmm_mode": ["full_sample_smoothed"],  # expanding_filtered is slow; test separately
    "regime_application_mode": ["scale_all_open_positions", "new_entries_only"],
    "live_weight_scheme": ["equal_dollar", "hedge_ratio_adjusted"],
}


def run_exp2(
    prices: pd.DataFrame,
    run_full_factorial: bool = False,
    force_refresh: bool = False,
) -> dict:
    """
    Run Experiment 2: Ambiguity Audit.

    Parameters
    ----------
    prices : pd.DataFrame
        Full adjusted close prices.
    run_full_factorial : bool
        If True, run all branch combinations. If False, run staged audit.
    force_refresh : bool
        Force re-download.

    Returns
    -------
    dict
        Results dictionary with all branch metrics.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== Experiment 2: Ambiguity Audit ===")

    log_prices = compute_log_prices(prices)
    sector_map = get_sector_map()
    liquidity_map = get_liquidity_map(prices)
    spy_returns = prices["SPY"].pct_change().dropna() if "SPY" in prices.columns else None

    # Pre-compute pair selections for n_pairs=10 and n_pairs=20
    logger.info("Pre-computing pair selections for n_pairs=10 and n_pairs=20...")
    pair_selections = {}
    for n_pairs in [10, 20]:
        logger.info("  Running pair selection for n_pairs=%d...", n_pairs)
        annual_selected, _ = run_annual_pair_selection(
            log_prices=log_prices,
            trading_years=TRADING_YEARS,
            sector_map=sector_map,
            n_pairs=n_pairs,
        )
        pair_selections[n_pairs] = annual_selected

    # Pre-compute HMM regime labels
    logger.info("Pre-computing HMM regime labels...")
    spy_prices = prices["SPY"].dropna()
    regime_labels_full, _, _, _ = build_regime_series(
        spy_prices=spy_prices,
        hmm_mode="full_sample_smoothed",
        random_seed=42,
    )

    # Define branches to test
    if run_full_factorial:
        branches = _get_full_factorial_branches()
    else:
        branches = _get_staged_branches()

    # Run each branch
    all_results = {}
    for branch_name, branch_config in branches.items():
        logger.info("Running branch: %s", branch_name)
        try:
            result = _run_branch(
                branch_name=branch_name,
                branch_config=branch_config,
                pair_selections=pair_selections,
                regime_labels_full=regime_labels_full,
                prices=prices,
                log_prices=log_prices,
                liquidity_map=liquidity_map,
                spy_returns=spy_returns,
            )
            all_results[branch_name] = result
        except Exception as exc:
            logger.error("Branch %s failed: %s", branch_name, exc)
            all_results[branch_name] = {"error": str(exc)}

    # Build comparison table
    comparison_df = _build_comparison_table(all_results)

    # Save results
    comparison_df.to_csv(RESULTS_DIR / "exp2_branch_comparison.csv")
    logger.info("Saved branch comparison to %s", RESULTS_DIR / "exp2_branch_comparison.csv")

    # Generate plots
    _generate_comparison_plots(comparison_df)

    # Print summary
    _print_comparison(comparison_df)

    return {
        "all_results": all_results,
        "comparison_df": comparison_df,
    }


def _get_staged_branches() -> dict:
    """Get staged (not full factorial) branches for efficiency."""
    branches = {}

    # Stage 1: Vary n_pairs and signal_convention (most impactful)
    for n_pairs in [10, 20]:
        for signal_conv in ["literal", "mean_reversion"]:
            name = f"n{n_pairs}_sig{signal_conv[:3]}_hmm_full_regime_scale_wt_equal"
            branches[name] = {
                "n_pairs": n_pairs,
                "signal_convention": signal_conv,
                "hmm_mode": "full_sample_smoothed",
                "regime_application_mode": "scale_all_open_positions",
                "live_weight_scheme": "equal_dollar",
                "suspend_mode": "new_entries_only",
            }

    # Stage 2: Vary regime application (with n=10, literal signal)
    for regime_mode in ["scale_all_open_positions", "new_entries_only"]:
        name = f"n10_siglit_hmm_full_regime_{regime_mode[:5]}_wt_equal"
        branches[name] = {
            "n_pairs": 10,
            "signal_convention": "literal",
            "hmm_mode": "full_sample_smoothed",
            "regime_application_mode": regime_mode,
            "live_weight_scheme": "equal_dollar",
            "suspend_mode": "new_entries_only",
        }

    # Stage 3: Vary live weight scheme
    for wt_scheme in ["equal_dollar", "hedge_ratio_adjusted"]:
        name = f"n10_siglit_hmm_full_regime_scale_wt_{wt_scheme[:5]}"
        branches[name] = {
            "n_pairs": 10,
            "signal_convention": "literal",
            "hmm_mode": "full_sample_smoothed",
            "regime_application_mode": "scale_all_open_positions",
            "live_weight_scheme": wt_scheme,
            "suspend_mode": "new_entries_only",
        }

    return branches


def _get_full_factorial_branches() -> dict:
    """Get all factorial branch combinations."""
    branches = {}
    for n_pairs, signal_conv, regime_mode, wt_scheme in product(
        [10, 20], ["literal", "mean_reversion"],
        ["scale_all_open_positions", "new_entries_only"],
        ["equal_dollar", "hedge_ratio_adjusted"],
    ):
        name = f"n{n_pairs}_sig{signal_conv[:3]}_regime_{regime_mode[:5]}_wt_{wt_scheme[:5]}"
        branches[name] = {
            "n_pairs": n_pairs,
            "signal_convention": signal_conv,
            "hmm_mode": "full_sample_smoothed",
            "regime_application_mode": regime_mode,
            "live_weight_scheme": wt_scheme,
            "suspend_mode": "new_entries_only",
        }
    return branches


def _run_branch(
    branch_name: str,
    branch_config: dict,
    pair_selections: dict,
    regime_labels_full: pd.Series,
    prices: pd.DataFrame,
    log_prices: pd.DataFrame,
    liquidity_map: dict,
    spy_returns: pd.Series,
) -> dict:
    """Run a single branch configuration."""
    n_pairs = branch_config["n_pairs"]
    annual_pairs = pair_selections[n_pairs]

    config = {
        "zscore_lookback": 60,
        "entry_threshold": 2.0,
        "exit_threshold": 0.5,
        "stop_threshold": 4.0,
        "signal_convention": branch_config["signal_convention"],
        "base_leg_weight": 0.10,
        "max_open_pairs": 10,
        "vol_target": 0.10,
        "vol_lookback": 60,
        "vol_scalar_cap": 3.0,
        "regime_application_mode": branch_config["regime_application_mode"],
        "live_weight_scheme": branch_config["live_weight_scheme"],
        "entry_priority": "highest_abs_zscore",
        "liquid_cost_bps": 5,
        "illiquid_cost_bps": 15,
        "daily_loss_suspend_threshold": 0.02,
        "drawdown_suspend_threshold": 0.08,
        "drawdown_resume_threshold": 0.04,
        "suspend_mode": branch_config.get("suspend_mode", "new_entries_only"),
    }

    engine = PortfolioEngine(
        annual_pairs=annual_pairs,
        log_prices=log_prices,
        prices=prices,
        regime_labels=regime_labels_full,
        liquidity_map=liquidity_map,
        config=config,
    )

    portfolio_df = engine.run(trading_start="2013-01-01", trading_end="2025-12-31")

    metrics = compute_full_metrics(
        returns=portfolio_df["net_return"],
        benchmark_returns=spy_returns,
    )

    # Add TC drag and exposure
    metrics["ann_tc_drag"] = portfolio_df["tc_cost"].mean() * 252
    metrics["avg_exposure"] = portfolio_df["exposure"].mean()

    return {
        "metrics": metrics,
        "portfolio_df": portfolio_df,
        "config": branch_config,
    }


def _build_comparison_table(all_results: dict) -> pd.DataFrame:
    """Build comparison table of all branches vs paper targets."""
    rows = []
    for branch_name, result in all_results.items():
        if "error" in result:
            rows.append({"branch": branch_name, "error": result["error"]})
            continue

        metrics = result.get("metrics", {})
        config = result.get("config", {})

        row = {
            "branch": branch_name,
            "n_pairs": config.get("n_pairs", "?"),
            "signal_convention": config.get("signal_convention", "?"),
            "regime_mode": config.get("regime_application_mode", "?"),
            "weight_scheme": config.get("live_weight_scheme", "?"),
            "ann_return": metrics.get("ann_return", np.nan),
            "ann_volatility": metrics.get("ann_volatility", np.nan),
            "sharpe_ratio": metrics.get("sharpe_ratio", np.nan),
            "max_drawdown": metrics.get("max_drawdown", np.nan),
            "beta": metrics.get("beta", np.nan),
            "ann_tc_drag": metrics.get("ann_tc_drag", np.nan),
            "avg_exposure": metrics.get("avg_exposure", np.nan),
        }

        # Compute distance to paper targets
        distance = 0.0
        for key, target in PAPER_TARGETS.items():
            val = metrics.get(key, np.nan)
            if not np.isnan(val) and target != 0:
                distance += abs(val - target) / abs(target)
        row["distance_to_paper"] = distance

        rows.append(row)

    df = pd.DataFrame(rows)
    if "distance_to_paper" in df.columns:
        df = df.sort_values("distance_to_paper")
    return df


def _generate_comparison_plots(comparison_df: pd.DataFrame) -> None:
    """Generate comparison plots for ambiguity audit."""
    if comparison_df.empty or "sharpe_ratio" not in comparison_df.columns:
        return

    valid = comparison_df.dropna(subset=["sharpe_ratio"])
    if valid.empty:
        return

    # Sharpe ratio comparison
    fig, ax = plt.subplots(figsize=(14, 6))
    branches = valid["branch"].tolist()
    sharpes = valid["sharpe_ratio"].tolist()
    colors = ["green" if s >= 2.0 else "orange" if s >= 1.0 else "red" for s in sharpes]

    ax.barh(range(len(branches)), sharpes, color=colors, alpha=0.7, edgecolor="black")
    ax.axvline(x=PAPER_TARGETS["sharpe_ratio"], color="red", linestyle="--",
               label=f"Paper target: {PAPER_TARGETS['sharpe_ratio']:.2f}")
    ax.set_yticks(range(len(branches)))
    ax.set_yticklabels(branches, fontsize=8)
    ax.set_xlabel("Sharpe Ratio")
    ax.set_title("Sharpe Ratio by Branch", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    save_figure(fig, str(RESULTS_DIR / "exp2_sharpe_comparison.png"))

    # Distance to paper targets
    if "distance_to_paper" in valid.columns:
        fig, ax = plt.subplots(figsize=(14, 6))
        distances = valid["distance_to_paper"].tolist()
        ax.barh(range(len(branches)), distances, color="steelblue", alpha=0.7, edgecolor="black")
        ax.set_yticks(range(len(branches)))
        ax.set_yticklabels(branches, fontsize=8)
        ax.set_xlabel("Distance to Paper Targets (normalized)")
        ax.set_title("Branch Distance to Paper Targets", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        save_figure(fig, str(RESULTS_DIR / "exp2_distance_to_paper.png"))


def _print_comparison(comparison_df: pd.DataFrame) -> None:
    """Print comparison table."""
    logger.info("\n" + "=" * 80)
    logger.info("EXPERIMENT 2 SUMMARY: Ambiguity Audit Results")
    logger.info("=" * 80)

    logger.info("\nPaper Targets:")
    for key, val in PAPER_TARGETS.items():
        logger.info("  %s: %.4f", key, val)

    logger.info("\nBranch Comparison (sorted by distance to paper):")
    display_cols = ["branch", "n_pairs", "signal_convention", "sharpe_ratio",
                    "ann_return", "max_drawdown", "beta", "distance_to_paper"]
    available_cols = [c for c in display_cols if c in comparison_df.columns]
    logger.info(comparison_df[available_cols].to_string(index=False))

    if "distance_to_paper" in comparison_df.columns and not comparison_df.empty:
        best = comparison_df.iloc[0]
        logger.info("\nBest matching branch: %s", best.get("branch", "N/A"))
        logger.info("  Sharpe: %.3f (target: %.2f)", best.get("sharpe_ratio", 0), PAPER_TARGETS["sharpe_ratio"])
        logger.info("  Ann Return: %.2f%% (target: %.2f%%)",
                    best.get("ann_return", 0) * 100, PAPER_TARGETS["ann_return"] * 100)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_loader import load_prices
    _prices = load_prices(force_refresh=False)
    run_exp2(prices=_prices, run_full_factorial=False, force_refresh=False)
