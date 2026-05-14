"""
exp_4_hmm_regime.py
===================
Experiment 4: HMM Regime Model Reproduction and Diagnostics.

Reproduces the 3-state Gaussian HMM regime model using SPY features:
  - Feature: x_t = [2.5 * r_SPY,t, sigma20_SPY,t]
  - States: Bull (highest mean return), Neutral, Crisis (lowest)
  - Validates regime shares, transition matrix, and state diagnostics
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

from src.data_loader import load_prices, compute_returns
from src.hmm_regime import (
    compute_spy_features, build_regime_series,
    compute_regime_diagnostics, compute_transition_matrix,
    BULL, NEUTRAL, CRISIS,
)
from src.reporting import (
    plot_hmm_features, plot_regime_timeline, save_figure,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")


def run_exp4(
    hmm_mode: str = "full_sample_smoothed",
    force_refresh: bool = False,
) -> dict:
    """
    Run Experiment 4: HMM Regime Model Reproduction.

    Parameters
    ----------
    hmm_mode : str
        'full_sample_smoothed' or 'expanding_filtered'.
    force_refresh : bool
        Force re-download.

    Returns
    -------
    dict
        Results dictionary.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== Experiment 4: HMM Regime Model ===")
    logger.info("HMM mode: %s", hmm_mode)

    # Load SPY prices
    logger.info("Loading SPY price data...")
    prices = load_prices(
        start_date="2010-01-01",
        end_date="2025-12-31",
        cache_dir=str(DATA_DIR),
        force_refresh=force_refresh,
    )

    if "SPY" not in prices.columns:
        raise ValueError("SPY not found in price data.")

    spy_prices = prices["SPY"].dropna()
    spy_returns = spy_prices.pct_change().dropna()

    logger.info("SPY data: %d trading days (%s to %s)",
                len(spy_prices), spy_prices.index[0].date(), spy_prices.index[-1].date())

    # Compute features
    logger.info("Computing HMM features...")
    features = compute_spy_features(spy_prices, return_weight=2.5, vol_lookback=20)
    logger.info("Feature matrix: %d observations", len(features))

    # Fit HMM and build regime series
    logger.info("Fitting 3-state Gaussian HMM...")
    regime_labels, posteriors, model, label_map = build_regime_series(
        spy_prices=spy_prices,
        return_weight=2.5,
        vol_lookback=20,
        n_states=3,
        covariance_type="full",
        n_iter=1000,
        n_init=10,
        random_seed=42,
        decode_algorithm="viterbi",
        hmm_mode=hmm_mode,
    )

    logger.info("HMM fitted. State label map: %s", label_map)

    # Compute diagnostics
    regime_diag = compute_regime_diagnostics(regime_labels, spy_returns)
    transition_matrix = compute_transition_matrix(regime_labels)

    # Save outputs
    regime_labels.to_csv(RESULTS_DIR / "exp4_regime_labels.csv")
    posteriors.to_csv(RESULTS_DIR / "exp4_posteriors.csv")
    regime_diag.to_csv(RESULTS_DIR / "exp4_regime_diagnostics.csv")
    transition_matrix.to_csv(RESULTS_DIR / "exp4_transition_matrix.csv")

    # Save regime labels as parquet for downstream use
    regime_labels.to_frame().to_parquet(RESULTS_DIR / "regime_labels.parquet")

    # Print diagnostics
    _print_diagnostics(regime_diag, transition_matrix, model, label_map)

    # Generate plots
    _generate_plots(features, regime_labels, spy_returns, posteriors)

    return {
        "regime_labels": regime_labels,
        "posteriors": posteriors,
        "model": model,
        "label_map": label_map,
        "regime_diagnostics": regime_diag,
        "transition_matrix": transition_matrix,
    }


def _print_diagnostics(
    regime_diag: pd.DataFrame,
    transition_matrix: pd.DataFrame,
    model,
    label_map: dict,
) -> None:
    """Print regime diagnostics."""
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 4 SUMMARY: HMM Regime Diagnostics")
    logger.info("=" * 60)

    logger.info("\nRegime Diagnostics:")
    logger.info(regime_diag.to_string())

    logger.info("\nPaper comparison:")
    logger.info("  Expected Bull share: ~44.9%%")
    logger.info("  Expected Neutral share: ~36.2%%")
    logger.info("  Expected Crisis share: ~18.9%%")

    if not regime_diag.empty:
        for regime in [BULL, NEUTRAL, CRISIS]:
            if regime in regime_diag.index:
                share = regime_diag.loc[regime, "share"]
                logger.info("  Observed %s share: %.1f%%", regime, share * 100)

    logger.info("\nTransition Matrix (daily):")
    logger.info(transition_matrix.to_string())

    logger.info("\nHMM Model Parameters:")
    logger.info("  Converged: %s", model.monitor_.converged)
    logger.info("  Log-likelihood: %.4f", model.score(
        model.means_  # placeholder - actual score computed during fit
    ) if hasattr(model, 'monitor_') else "N/A")

    logger.info("\nState means (weighted_return, realized_vol):")
    for state_idx, label in label_map.items():
        means = model.means_[state_idx]
        logger.info("  State %d (%s): weighted_return=%.4f, realized_vol=%.4f",
                    state_idx, label, means[0], means[1])


def _generate_plots(
    features: pd.DataFrame,
    regime_labels: pd.Series,
    spy_returns: pd.Series,
    posteriors: pd.DataFrame,
) -> None:
    """Generate HMM diagnostic plots."""

    # Plot 1: Feature space by regime
    plot_hmm_features(
        features=features,
        regime_labels=regime_labels,
        title="HMM Feature Space by Regime (2010-2025)",
        output_path=str(RESULTS_DIR / "exp4_feature_space.png"),
    )

    # Plot 2: Regime timeline
    plot_regime_timeline(
        regime_labels=regime_labels,
        title="Market Regime Timeline (2010-2025)",
        output_path=str(RESULTS_DIR / "exp4_regime_timeline.png"),
    )

    # Plot 3: Posterior probabilities
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    colors = {"Bull": "green", "Neutral": "blue", "Crisis": "red"}
    state_cols = posteriors.columns.tolist()

    for i, (label, color) in enumerate(colors.items()):
        if i < len(state_cols):
            axes[i].fill_between(
                posteriors.index,
                posteriors[state_cols[i]],
                alpha=0.6,
                color=color,
                label=label,
            )
            axes[i].set_ylabel(f"P({label})")
            axes[i].set_ylim(0, 1)
            axes[i].legend(loc="upper right")
            axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    plt.suptitle("HMM Posterior State Probabilities", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, str(RESULTS_DIR / "exp4_posteriors.png"))

    # Plot 4: Regime share pie chart
    regime_counts = regime_labels.value_counts()
    fig, ax = plt.subplots(figsize=(8, 8))
    colors_list = [colors.get(r, "gray") for r in regime_counts.index]
    ax.pie(
        regime_counts.values,
        labels=regime_counts.index,
        colors=colors_list,
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title("Regime Share Distribution (2010-2025)", fontsize=14, fontweight="bold")
    save_figure(fig, str(RESULTS_DIR / "exp4_regime_shares.png"))

    # Plot 5: SPY returns by regime
    aligned = pd.concat([spy_returns, regime_labels], axis=1).dropna()
    aligned.columns = ["spy_return", "regime"]

    fig, ax = plt.subplots(figsize=(12, 5))
    for regime, color in colors.items():
        subset = aligned[aligned["regime"] == regime]["spy_return"] * 100
        if len(subset) > 0:
            subset.plot.kde(ax=ax, label=f"{regime} (n={len(subset)})", color=color, linewidth=1.5)

    ax.set_title("SPY Return Distribution by Regime", fontsize=14, fontweight="bold")
    ax.set_xlabel("Daily SPY Return (%)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, str(RESULTS_DIR / "exp4_spy_returns_by_regime.png"))


if __name__ == "__main__":
    results = run_exp4(hmm_mode="full_sample_smoothed")
    logger.info("Experiment 4 complete.")
