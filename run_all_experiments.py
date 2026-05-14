"""
run_all_experiments.py
======================
Master script to run all ARCANA strategy experiments.

Execution order:
  1. exp_1: Core literal replication (full pipeline)
  2. exp_2: Ambiguity audit (sensitivity analysis)
  3. exp_3: Pair selection validation (standalone)
  4. exp_4: HMM regime model (standalone)
  5. exp_5: Trading engine evaluation (uses exp_1 outputs)
  6. exp_6: Performance evaluation (uses exp_1 outputs)
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/run_all.log"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    """Run all experiments in sequence."""
    logger.info("=" * 70)
    logger.info("ARCANA STRATEGY - RUNNING ALL EXPERIMENTS")
    logger.info("=" * 70)

    # ─── Experiment 1: Core Replication ──────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EXPERIMENT 1: Core Literal Replication")
    logger.info("=" * 50)

    try:
        from exp.exp_1_core_replication import run_exp1
        exp1_results = run_exp1(force_refresh=False)
        logger.info("Experiment 1 COMPLETE")
    except Exception as exc:
        logger.error("Experiment 1 FAILED: %s", exc, exc_info=True)
        exp1_results = None

    # ─── Experiment 3: Pair Selection Validation ─────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EXPERIMENT 3: Pair Selection Validation")
    logger.info("=" * 50)

    try:
        from exp.exp_3_pair_selection import run_exp3
        exp3_results = run_exp3(n_pairs=10)
        logger.info("Experiment 3 COMPLETE")
    except Exception as exc:
        logger.error("Experiment 3 FAILED: %s", exc, exc_info=True)
        exp3_results = None

    # ─── Experiment 4: HMM Regime Model ──────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EXPERIMENT 4: HMM Regime Model")
    logger.info("=" * 50)

    try:
        from exp.exp_4_hmm_regime import run_exp4
        exp4_results = run_exp4(hmm_mode="full_sample_smoothed")
        logger.info("Experiment 4 COMPLETE")
    except Exception as exc:
        logger.error("Experiment 4 FAILED: %s", exc, exc_info=True)
        exp4_results = None

    # ─── Experiment 5: Trading Engine ────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EXPERIMENT 5: Trading Engine Evaluation")
    logger.info("=" * 50)

    if exp1_results is not None:
        try:
            from exp.exp_5_trading_engine import run_exp5
            exp5_results = run_exp5(
                annual_pairs=exp1_results["annual_selected"],
                regime_labels=exp1_results["regime_labels"],
                prices=exp1_results["prices"],
            )
            logger.info("Experiment 5 COMPLETE")
        except Exception as exc:
            logger.error("Experiment 5 FAILED: %s", exc, exc_info=True)
            exp5_results = None
    else:
        logger.warning("Skipping Experiment 5 (requires Experiment 1 outputs)")
        exp5_results = None

    # ─── Experiment 6: Performance Evaluation ────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EXPERIMENT 6: Performance Evaluation")
    logger.info("=" * 50)

    if exp1_results is not None:
        try:
            from exp.exp_6_performance_evaluation import run_exp6
            portfolio_df = exp1_results["portfolio_df"]
            prices = exp1_results["prices"]
            spy_returns = prices["SPY"].pct_change().dropna() if "SPY" in prices.columns else None

            exp6_results = run_exp6(
                net_returns=portfolio_df["net_return"],
                gross_returns=portfolio_df["gross_return"],
                spy_returns=spy_returns,
                regime_labels=portfolio_df["regime"],
                label="ARCANA",
            )
            logger.info("Experiment 6 COMPLETE")
        except Exception as exc:
            logger.error("Experiment 6 FAILED: %s", exc, exc_info=True)
            exp6_results = None
    else:
        logger.warning("Skipping Experiment 6 (requires Experiment 1 outputs)")
        exp6_results = None

    # ─── Experiment 2: Ambiguity Audit ───────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EXPERIMENT 2: Ambiguity Audit")
    logger.info("=" * 50)

    if exp1_results is not None:
        try:
            from exp.exp_2_ambiguity_audit import run_exp2
            exp2_results = run_exp2(
                prices=exp1_results["prices"],
                run_full_factorial=False,
            )
            logger.info("Experiment 2 COMPLETE")
        except Exception as exc:
            logger.error("Experiment 2 FAILED: %s", exc, exc_info=True)
            exp2_results = None
    else:
        logger.warning("Skipping Experiment 2 (requires price data)")
        exp2_results = None

    # ─── Final Summary ────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info("=" * 70)
    logger.info("Results saved to: %s/", RESULTS_DIR)

    # List all output files
    output_files = sorted(RESULTS_DIR.glob("*"))
    logger.info("\nOutput files:")
    for f in output_files:
        logger.info("  %s", f.name)


if __name__ == "__main__":
    main()
