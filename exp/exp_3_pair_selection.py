"""
exp_3_pair_selection.py
=======================
Experiment 3: Pair-Selection Engine Validation and Annual Formation Diagnostics.

Validates the annual pair-selection subsystem:
  - Within-sector candidate generation
  - Rolling 3-year cointegration testing
  - OU half-life filtering
  - Quality-score ranking
  - Annual pair selection diagnostics for 2013-2025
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

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import (
    load_prices, compute_log_prices, get_sector_map, get_pair_eligible_tickers
)
from src.universe_builder import (
    build_sector_groups, enumerate_candidate_pairs,
    filter_pairs_by_data_availability, get_formation_window,
)
from src.pair_selector import (
    run_annual_pair_selection, diagnostics_to_dataframe,
)
from src.reporting import save_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")
TRADING_YEARS = list(range(2013, 2026))


def run_exp3(
    n_pairs: int = 10,
    force_refresh: bool = False,
) -> dict:
    """
    Run Experiment 3: Annual pair selection diagnostics.

    Parameters
    ----------
    n_pairs : int
        Number of pairs to select per year.
    force_refresh : bool
        Force re-download of price data.

    Returns
    -------
    dict
        Results dictionary.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== Experiment 3: Pair Selection Validation ===")

    # Load prices
    logger.info("Loading price data...")
    prices = load_prices(
        start_date="2010-01-01",
        end_date="2025-12-31",
        cache_dir=str(DATA_DIR),
        force_refresh=force_refresh,
    )
    logger.info("Loaded prices: %d dates x %d tickers", len(prices), len(prices.columns))

    # Compute log prices
    log_prices = compute_log_prices(prices)

    # Get sector map
    sector_map = get_sector_map()

    # Run annual pair selection
    logger.info("Running annual pair selection for years %d-%d...", TRADING_YEARS[0], TRADING_YEARS[-1])
    annual_selected, full_diagnostics = run_annual_pair_selection(
        log_prices=log_prices,
        trading_years=TRADING_YEARS,
        sector_map=sector_map,
        n_pairs=n_pairs,
        window_years=3,
        adf_significance=0.05,
        half_life_min=5.0,
        half_life_max=80.0,
        ar1_r2_min=0.05,
    )

    # Build selected pairs DataFrame
    selected_df = diagnostics_to_dataframe(annual_selected)

    # Save outputs
    if not full_diagnostics.empty:
        full_diagnostics.to_parquet(RESULTS_DIR / "exp3_full_diagnostics.parquet")
        full_diagnostics.to_csv(RESULTS_DIR / "exp3_full_diagnostics.csv", index=False)

    if not selected_df.empty:
        selected_df.to_parquet(RESULTS_DIR / "exp3_selected_pairs.parquet")
        selected_df.to_csv(RESULTS_DIR / "exp3_selected_pairs.csv", index=False)

    # Compute summary statistics
    summary = _compute_selection_summary(annual_selected, full_diagnostics, sector_map)

    # Generate plots
    _plot_pair_selection_diagnostics(annual_selected, full_diagnostics, selected_df)

    # Print summary
    _print_summary(summary, annual_selected, selected_df)

    return {
        "annual_selected": annual_selected,
        "full_diagnostics": full_diagnostics,
        "selected_df": selected_df,
        "summary": summary,
    }


def _compute_selection_summary(
    annual_selected: dict,
    full_diagnostics: pd.DataFrame,
    sector_map: dict,
) -> dict:
    """Compute summary statistics for pair selection."""
    summary = {}

    # Annual counts
    annual_counts = {year: len(pairs) for year, pairs in annual_selected.items()}
    summary["annual_selected_counts"] = annual_counts
    summary["total_pair_years"] = sum(annual_counts.values())

    # Sector distribution of selected pairs
    sector_counts: dict[str, int] = {}
    for year, pairs in annual_selected.items():
        for p in pairs:
            sector_counts[p.sector] = sector_counts.get(p.sector, 0) + 1
    summary["sector_distribution"] = sector_counts

    # Diagnostics statistics
    if not full_diagnostics.empty:
        selected_only = full_diagnostics[full_diagnostics["selected"]]
        summary["mean_half_life"] = selected_only["half_life"].mean()
        summary["mean_ar1_r2"] = selected_only["ar1_r2"].mean()
        summary["mean_quality_score"] = selected_only["quality_score"].mean()
        summary["mean_adf_pvalue"] = selected_only["adf_pvalue"].mean()

        # Candidate counts per year
        if "year" in full_diagnostics.columns:
            candidate_counts = full_diagnostics.groupby("year").size()
            summary["annual_candidate_counts"] = candidate_counts.to_dict()

    return summary


def _plot_pair_selection_diagnostics(
    annual_selected: dict,
    full_diagnostics: pd.DataFrame,
    selected_df: pd.DataFrame,
) -> None:
    """Generate diagnostic plots for pair selection."""

    if selected_df.empty:
        logger.warning("No selected pairs to plot.")
        return

    # Plot 1: Annual selected pair counts
    fig, ax = plt.subplots(figsize=(12, 5))
    years = sorted(annual_selected.keys())
    counts = [len(annual_selected[y]) for y in years]
    ax.bar(years, counts, color="steelblue", alpha=0.7, edgecolor="black")
    ax.set_title("Annual Selected Pair Counts", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Selected Pairs")
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, str(RESULTS_DIR / "exp3_annual_pair_counts.png"))

    # Plot 2: Half-life distribution
    if not selected_df.empty and "half_life" in selected_df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(selected_df["half_life"].dropna(), bins=30, color="steelblue", alpha=0.7, edgecolor="black")
        ax.axvline(x=5, color="red", linestyle="--", label="Min (5 days)")
        ax.axvline(x=80, color="red", linestyle="--", label="Max (80 days)")
        ax.set_title("Half-Life Distribution of Selected Pairs", fontsize=14, fontweight="bold")
        ax.set_xlabel("Half-Life (Trading Days)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(True, alpha=0.3)
        save_figure(fig, str(RESULTS_DIR / "exp3_halflife_distribution.png"))

    # Plot 3: Sector distribution
    if not selected_df.empty and "sector" in selected_df.columns:
        sector_counts = selected_df["sector"].value_counts()
        fig, ax = plt.subplots(figsize=(12, 5))
        sector_counts.plot(kind="bar", ax=ax, color="steelblue", alpha=0.7, edgecolor="black")
        ax.set_title("Sector Distribution of Selected Pairs (All Years)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Sector")
        ax.set_ylabel("Total Pair-Years")
        plt.xticks(rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")
        save_figure(fig, str(RESULTS_DIR / "exp3_sector_distribution.png"))

    # Plot 4: Quality score vs half-life scatter
    if not selected_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(
            selected_df["half_life"],
            selected_df["ar1_r2"],
            c=selected_df["quality_score"],
            cmap="viridis",
            alpha=0.6,
            s=20,
        )
        plt.colorbar(scatter, ax=ax, label="Quality Score (R²/Half-Life)")
        ax.set_title("AR(1) R² vs Half-Life for Selected Pairs", fontsize=14, fontweight="bold")
        ax.set_xlabel("Half-Life (Trading Days)")
        ax.set_ylabel("AR(1) R²")
        ax.grid(True, alpha=0.3)
        save_figure(fig, str(RESULTS_DIR / "exp3_quality_scatter.png"))


def _print_summary(
    summary: dict,
    annual_selected: dict,
    selected_df: pd.DataFrame,
) -> None:
    """Print summary statistics."""
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 3 SUMMARY: Pair Selection Diagnostics")
    logger.info("=" * 60)
    logger.info("Total pair-years selected: %d", summary.get("total_pair_years", 0))
    logger.info("Annual selected counts:")
    for year, count in sorted(summary.get("annual_selected_counts", {}).items()):
        logger.info("  %d: %d pairs", year, count)

    logger.info("\nSector distribution:")
    for sector, count in sorted(summary.get("sector_distribution", {}).items(), key=lambda x: -x[1]):
        logger.info("  %s: %d pair-years", sector, count)

    if "mean_half_life" in summary:
        logger.info("\nSelected pair diagnostics:")
        logger.info("  Mean half-life: %.1f days", summary["mean_half_life"])
        logger.info("  Mean AR(1) R²: %.4f", summary["mean_ar1_r2"])
        logger.info("  Mean quality score: %.6f", summary["mean_quality_score"])

    # Paper comparison
    logger.info("\nPaper comparison (Table 1, 20 pairs/year = 260 total):")
    logger.info("  Our total pair-years: %d", summary.get("total_pair_years", 0))
    logger.info("  Expected (10 pairs/year x 13 years): 130")
    logger.info("  Expected (20 pairs/year x 13 years): 260")


if __name__ == "__main__":
    results = run_exp3(n_pairs=10)
    logger.info("Experiment 3 complete.")
