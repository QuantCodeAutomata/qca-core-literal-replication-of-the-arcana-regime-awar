"""
portfolio_engine.py
===================
Daily portfolio construction and P&L engine for the ARCANA pairs strategy.

Implements:
  - Regime-based position scaling
  - Volatility targeting
  - Maximum open pairs constraint
  - Transaction cost application
  - Portfolio circuit breakers
  - Daily P&L computation
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.pair_selector import PairDiagnostics
from src.signal_engine import (
    SIGNAL_LONG, SIGNAL_SHORT, SIGNAL_FLAT,
    compute_spread_live, compute_rolling_zscore, generate_pair_signals,
)
from src.cost_model import compute_portfolio_transaction_costs
from src.risk_controls import RiskController

logger = logging.getLogger(__name__)

# Regime scalar mapping
REGIME_SCALARS = {
    "Bull": 1.0,
    "Neutral": 0.7,
    "Crisis": 0.0,
}


def compute_vol_target_scalar(
    portfolio_returns: pd.Series,
    vol_target: float = 0.10,
    vol_lookback: int = 60,
    vol_scalar_cap: float = 3.0,
    trading_days: int = 252,
) -> float:
    """
    Compute volatility-targeting scalar.

    v_t = min(cap, vol_target / sigma_p_ann_60)

    Parameters
    ----------
    portfolio_returns : pd.Series
        Historical portfolio returns (trailing).
    vol_target : float
        Target annualized volatility (default 10%).
    vol_lookback : int
        Lookback window for realized volatility.
    vol_scalar_cap : float
        Maximum scalar (default 3.0).
    trading_days : int
        Trading days per year for annualization.

    Returns
    -------
    float
        Volatility-targeting scalar.
    """
    if len(portfolio_returns) < 2:
        return 1.0

    recent = portfolio_returns.iloc[-vol_lookback:]
    if len(recent) < 2:
        return 1.0

    sigma_daily = recent.std()
    if sigma_daily <= 0 or np.isnan(sigma_daily):
        return 1.0

    sigma_ann = sigma_daily * np.sqrt(trading_days)
    scalar = vol_target / sigma_ann
    return min(scalar, vol_scalar_cap)


def compute_target_weights(
    pair_diag: PairDiagnostics,
    signal: int,
    regime: str,
    vol_scalar: float,
    base_leg_weight: float = 0.10,
    live_weight_scheme: str = "equal_dollar",
) -> tuple[float, float]:
    """
    Compute target weights for a pair's two legs.

    Parameters
    ----------
    pair_diag : PairDiagnostics
        Pair diagnostics with hedge ratio.
    signal : int
        Signal: 1 (long spread), -1 (short spread), 0 (flat).
    regime : str
        Current regime label.
    vol_scalar : float
        Volatility-targeting scalar.
    base_leg_weight : float
        Base weight per leg (default 10%).
    live_weight_scheme : str
        'equal_dollar' or 'hedge_ratio_adjusted'.

    Returns
    -------
    tuple
        (weight_a, weight_b) target weights for legs A and B.
    """
    if signal == SIGNAL_FLAT:
        return 0.0, 0.0

    regime_scalar = REGIME_SCALARS.get(regime, 1.0)
    effective_weight = base_leg_weight * regime_scalar * vol_scalar

    if live_weight_scheme == "equal_dollar":
        # Equal dollar per leg
        weight_a = effective_weight * signal
        weight_b = -effective_weight * signal
    elif live_weight_scheme == "hedge_ratio_adjusted":
        # Hedge-ratio-adjusted: leg B weight scaled by hedge ratio
        h = pair_diag.hedge_ratio
        weight_a = effective_weight * signal
        weight_b = -effective_weight * signal * h
    else:
        raise ValueError(f"Unknown live_weight_scheme: {live_weight_scheme}")

    return weight_a, weight_b


class PortfolioEngine:
    """
    Daily portfolio simulation engine for the ARCANA pairs strategy.

    Parameters
    ----------
    annual_pairs : dict
        Year -> list of PairDiagnostics.
    log_prices : pd.DataFrame
        Full log price history.
    prices : pd.DataFrame
        Full adjusted close price history.
    regime_labels : pd.Series
        Daily regime labels.
    liquidity_map : dict
        Ticker -> liquidity bucket.
    config : dict
        Strategy configuration parameters.
    """

    def __init__(
        self,
        annual_pairs: dict[int, list[PairDiagnostics]],
        log_prices: pd.DataFrame,
        prices: pd.DataFrame,
        regime_labels: pd.Series,
        liquidity_map: dict[str, str],
        config: Optional[dict] = None,
    ) -> None:
        self.annual_pairs = annual_pairs
        self.log_prices = log_prices
        self.prices = prices
        self.regime_labels = regime_labels
        self.liquidity_map = liquidity_map

        # Default config
        cfg = config or {}
        self.zscore_lookback = cfg.get("zscore_lookback", 60)
        self.entry_threshold = cfg.get("entry_threshold", 2.0)
        self.exit_threshold = cfg.get("exit_threshold", 0.5)
        self.stop_threshold = cfg.get("stop_threshold", 4.0)
        self.signal_convention = cfg.get("signal_convention", "literal")
        self.base_leg_weight = cfg.get("base_leg_weight", 0.10)
        self.max_open_pairs = cfg.get("max_open_pairs", 10)
        self.vol_target = cfg.get("vol_target", 0.10)
        self.vol_lookback = cfg.get("vol_lookback", 60)
        self.vol_scalar_cap = cfg.get("vol_scalar_cap", 3.0)
        self.regime_application_mode = cfg.get("regime_application_mode", "scale_all_open_positions")
        self.live_weight_scheme = cfg.get("live_weight_scheme", "equal_dollar")
        self.entry_priority = cfg.get("entry_priority", "highest_abs_zscore")
        self.liquid_cost_bps = cfg.get("liquid_cost_bps", 5)
        self.illiquid_cost_bps = cfg.get("illiquid_cost_bps", 15)

        # Risk controller
        self.risk_controller = RiskController(
            daily_loss_threshold=cfg.get("daily_loss_suspend_threshold", 0.02),
            drawdown_suspend_threshold=cfg.get("drawdown_suspend_threshold", 0.08),
            drawdown_resume_threshold=cfg.get("drawdown_resume_threshold", 0.04),
            suspend_mode=cfg.get("suspend_mode", "new_entries_only"),
        )

    def run(
        self,
        trading_start: str = "2013-01-01",
        trading_end: str = "2025-12-31",
    ) -> pd.DataFrame:
        """
        Run the full backtest simulation.

        Parameters
        ----------
        trading_start : str
            Start date for trading.
        trading_end : str
            End date for trading.

        Returns
        -------
        pd.DataFrame
            Daily portfolio results with columns:
            gross_return, tc_cost, net_return, exposure, n_open_pairs,
            regime, vol_scalar, drawdown.
        """
        trading_dates = self.prices.index[
            (self.prices.index >= pd.Timestamp(trading_start)) &
            (self.prices.index <= pd.Timestamp(trading_end))
        ]

        # Pre-compute spreads and z-scores for all pairs
        logger.info("Pre-computing spreads and z-scores...")
        spreads_cache: dict[tuple, pd.Series] = {}
        zscores_cache: dict[tuple, pd.Series] = {}

        for year, pairs in self.annual_pairs.items():
            year_start = pd.Timestamp(f"{year}-01-01")
            year_end = pd.Timestamp(f"{year}-12-31")
            lookback_start = year_start - pd.Timedelta(days=self.zscore_lookback * 3)

            extended_dates = self.log_prices.index[
                (self.log_prices.index >= lookback_start) &
                (self.log_prices.index <= year_end)
            ]

            for pd_diag in pairs:
                a, b = pd_diag.ticker_a, pd_diag.ticker_b
                h = pd_diag.hedge_ratio

                if a not in self.log_prices.columns or b not in self.log_prices.columns:
                    continue

                log_a = self.log_prices[a].reindex(extended_dates)
                log_b = self.log_prices[b].reindex(extended_dates)

                spread = compute_spread_live(log_a, log_b, h)
                zscore = compute_rolling_zscore(spread, lookback=self.zscore_lookback)

                year_dates = trading_dates[
                    (trading_dates >= year_start) & (trading_dates <= year_end)
                ]
                spreads_cache[(a, b, year)] = spread.reindex(year_dates)
                zscores_cache[(a, b, year)] = zscore.reindex(year_dates)

        # Main simulation loop
        logger.info("Running daily simulation from %s to %s", trading_start, trading_end)

        results = []
        portfolio_returns_history: list[float] = []

        # Track open positions: pair_key -> signal
        open_positions: dict[tuple, int] = {}
        prev_weights: dict[str, float] = {}
        current_year: Optional[int] = None

        self.risk_controller.reset()

        for date in trading_dates:
            year = date.year
            if year not in self.annual_pairs:
                continue

            # Year transition: close stale positions and reset circuit breaker
            if year != current_year:
                if current_year is not None:
                    # Close all positions from the previous year
                    stale_keys = [k for k in open_positions if k[2] != year]
                    for k in stale_keys:
                        del open_positions[k]
                    # Reset circuit breaker at year boundary (paper selects new pairs annually)
                    self.risk_controller.reset()
                    logger.info("Year %d → %d: reset circuit breaker, cleared %d stale positions",
                                current_year, year, len(stale_keys))
                current_year = year

            active_pairs = self.annual_pairs[year]
            regime = self.regime_labels.get(date, "Neutral")
            if pd.isna(regime):
                regime = "Neutral"

            # Compute vol scalar from trailing portfolio returns.
            # Require at least vol_lookback observations to avoid over-leverage during warm-up.
            if len(portfolio_returns_history) >= self.vol_lookback:
                hist_series = pd.Series(portfolio_returns_history)
                vol_scalar = compute_vol_target_scalar(
                    hist_series,
                    vol_target=self.vol_target,
                    vol_lookback=self.vol_lookback,
                    vol_scalar_cap=self.vol_scalar_cap,
                )
            else:
                vol_scalar = 1.0

            # Check risk controls
            allow_new_entries, allow_existing = self.risk_controller.check_controls()

            # If force_flatten mode and trading suspended, close all positions
            if not allow_existing:
                open_positions.clear()

            # Update signals for all active pairs
            pair_signals: dict[tuple, int] = {}
            pair_zscores: dict[tuple, float] = {}

            for pd_diag in active_pairs:
                a, b = pd_diag.ticker_a, pd_diag.ticker_b
                key = (a, b, year)

                z_series = zscores_cache.get(key)
                if z_series is None or date not in z_series.index:
                    continue

                z = z_series.get(date, np.nan)
                if np.isnan(z):
                    continue

                pair_zscores[key] = z

                # Get current position
                current_pos = open_positions.get(key, SIGNAL_FLAT)

                # Apply signal logic
                new_pos = self._update_signal(current_pos, z)
                pair_signals[key] = new_pos

            # Apply regime gating
            if self.regime_application_mode == "scale_all_open_positions":
                # Crisis zeros all positions
                regime_scalar = REGIME_SCALARS.get(regime, 1.0)
                if regime_scalar == 0.0:
                    pair_signals = {k: SIGNAL_FLAT for k in pair_signals}

            # Enforce max open pairs constraint
            # Count currently open + new entries
            currently_open = {k: v for k, v in pair_signals.items() if v != SIGNAL_FLAT}
            prev_open = {k: v for k, v in open_positions.items() if v != SIGNAL_FLAT}

            # New entries = pairs that were flat and now have a signal
            new_entries = {
                k: v for k, v in currently_open.items()
                if prev_open.get(k, SIGNAL_FLAT) == SIGNAL_FLAT and v != SIGNAL_FLAT
            }

            # If new entries are suspended, block them
            if not allow_new_entries:
                for k in new_entries:
                    pair_signals[k] = SIGNAL_FLAT

            # Re-compute new entries after suspension
            new_entries = {
                k: v for k, v in pair_signals.items()
                if prev_open.get(k, SIGNAL_FLAT) == SIGNAL_FLAT and v != SIGNAL_FLAT
            }

            # Enforce max open pairs
            n_existing_open = sum(1 for k, v in pair_signals.items()
                                  if prev_open.get(k, SIGNAL_FLAT) != SIGNAL_FLAT and v != SIGNAL_FLAT)
            slots_available = self.max_open_pairs - n_existing_open

            if len(new_entries) > slots_available:
                # Prioritize by absolute z-score
                if self.entry_priority == "highest_abs_zscore":
                    sorted_entries = sorted(
                        new_entries.keys(),
                        key=lambda k: abs(pair_zscores.get(k, 0)),
                        reverse=True,
                    )
                else:
                    sorted_entries = list(new_entries.keys())

                allowed_entries = set(sorted_entries[:max(0, slots_available)])
                for k in new_entries:
                    if k not in allowed_entries:
                        pair_signals[k] = SIGNAL_FLAT

            # Update open positions
            open_positions = {k: v for k, v in pair_signals.items() if v != SIGNAL_FLAT}

            # Compute target weights
            curr_weights: dict[str, float] = {}
            for pd_diag in active_pairs:
                a, b = pd_diag.ticker_a, pd_diag.ticker_b
                key = (a, b, year)
                signal = pair_signals.get(key, SIGNAL_FLAT)

                w_a, w_b = compute_target_weights(
                    pd_diag,
                    signal=signal,
                    regime=regime,
                    vol_scalar=vol_scalar,
                    base_leg_weight=self.base_leg_weight,
                    live_weight_scheme=self.live_weight_scheme,
                )

                if a in curr_weights:
                    curr_weights[a] += w_a
                else:
                    curr_weights[a] = w_a

                if b in curr_weights:
                    curr_weights[b] += w_b
                else:
                    curr_weights[b] = w_b

            # Compute transaction costs on weight changes (prev → curr)
            tc = compute_portfolio_transaction_costs(
                prev_weights=prev_weights,
                curr_weights=curr_weights,
                liquidity_map=self.liquidity_map,
                liquid_cost_bps=self.liquid_cost_bps,
                illiquid_cost_bps=self.illiquid_cost_bps,
            )

            # Gross return: use PREVIOUS day's weights applied to today's price move.
            # Signals are computed at end-of-day t and executed at open of t+1;
            # today's P&L is earned on the position held entering today (prev_weights).
            gross_return = self._compute_gross_return(prev_weights, date)

            net_return = gross_return - tc

            # Compute exposure from current (end-of-day) weights
            exposure = sum(abs(w) for w in curr_weights.values())
            n_open = len(open_positions)

            # Update state
            portfolio_returns_history.append(net_return)
            self.risk_controller.update(net_return)
            prev_weights = dict(curr_weights)

            results.append({
                "date": date,
                "gross_return": gross_return,
                "tc_cost": tc,
                "net_return": net_return,
                "exposure": exposure,
                "n_open_pairs": n_open,
                "regime": regime,
                "vol_scalar": vol_scalar,
                "drawdown": self.risk_controller.current_drawdown,
            })

        df = pd.DataFrame(results).set_index("date")
        logger.info("Simulation complete: %d trading days", len(df))
        return df

    def _update_signal(self, current_pos: int, z: float) -> int:
        """
        Update signal for a single pair based on current position and z-score.

        Two conventions are supported (paper is ambiguous):
        - 'mean_reversion' (standard): long spread when Z < -threshold (spread below mean),
          short spread when Z > +threshold (spread above mean). This is the classic
          mean-reversion pairs-trading convention.
        - 'literal': follows the paper's exact wording "open a long spread when Z_t > 2.0",
          i.e. long spread when Z > +threshold, short spread when Z < -threshold.
          This is a momentum convention and is documented as an ambiguity branch.

        Parameters
        ----------
        current_pos : int
            Current position signal.
        z : float
            Current z-score.

        Returns
        -------
        int
            New signal.
        """
        if current_pos == SIGNAL_FLAT:
            if self.signal_convention == "literal":
                # Paper literal wording: "open long spread when Z_t > 2.0"
                # Ambiguity note: this is momentum, not mean-reversion
                if z > self.entry_threshold:
                    return SIGNAL_LONG
                elif z < -self.entry_threshold:
                    return SIGNAL_SHORT
            else:
                # Standard mean-reversion convention
                if z < -self.entry_threshold:
                    return SIGNAL_LONG
                elif z > self.entry_threshold:
                    return SIGNAL_SHORT
            return SIGNAL_FLAT
        else:
            # Exit conditions (same for both conventions)
            if abs(z) < self.exit_threshold:
                return SIGNAL_FLAT
            if abs(z) > self.stop_threshold:
                return SIGNAL_FLAT
            return current_pos

    def _compute_gross_return(
        self,
        weights: dict[str, float],
        date: pd.Timestamp,
    ) -> float:
        """
        Compute gross portfolio return for a given date.

        Uses weights from previous day applied to today's returns.

        Parameters
        ----------
        weights : dict
            Current target weights (applied to today's returns).
        date : pd.Timestamp
            Current date.

        Returns
        -------
        float
            Gross portfolio return.
        """
        if not weights:
            return 0.0

        # Get today's returns
        if date not in self.prices.index:
            return 0.0

        date_idx = self.prices.index.get_loc(date)
        if date_idx == 0:
            return 0.0

        prev_date = self.prices.index[date_idx - 1]

        gross_return = 0.0
        for ticker, weight in weights.items():
            if ticker not in self.prices.columns:
                continue
            prev_price = self.prices.loc[prev_date, ticker]
            curr_price = self.prices.loc[date, ticker]

            if pd.isna(prev_price) or pd.isna(curr_price) or prev_price <= 0:
                continue

            ret = (curr_price - prev_price) / prev_price
            gross_return += weight * ret

        return gross_return
