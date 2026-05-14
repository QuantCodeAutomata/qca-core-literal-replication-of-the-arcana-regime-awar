"""
risk_controls.py
================
Portfolio-level risk controls and circuit breakers.

Circuit breakers:
1. Daily loss > 2%: suspend new entries for next trading day.
2. Drawdown > 8%: suspend trading until drawdown recovers to 4%.

AMBIGUITY: Paper does not define whether suspension means new entries only
or full liquidation. BRANCH: new_entries_only (documented).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RiskController:
    """
    Manages portfolio-level risk controls and circuit breakers.

    Parameters
    ----------
    daily_loss_threshold : float
        Daily loss threshold to suspend new entries (default 2%).
    drawdown_suspend_threshold : float
        Drawdown threshold to suspend trading (default 8%).
    drawdown_resume_threshold : float
        Drawdown level at which trading resumes (default 4%).
    suspend_mode : str
        'new_entries_only' or 'force_flatten'.
    """

    def __init__(
        self,
        daily_loss_threshold: float = 0.02,
        drawdown_suspend_threshold: float = 0.08,
        drawdown_resume_threshold: float = 0.04,
        suspend_mode: str = "new_entries_only",
    ) -> None:
        self.daily_loss_threshold = daily_loss_threshold
        self.drawdown_suspend_threshold = drawdown_suspend_threshold
        self.drawdown_resume_threshold = drawdown_resume_threshold
        self.suspend_mode = suspend_mode

        # State
        self._peak_value: float = 1.0
        self._current_value: float = 1.0
        self._prev_day_return: float = 0.0
        self._new_entries_suspended: bool = False
        self._trading_suspended: bool = False

    def reset(self) -> None:
        """Reset all state."""
        self._peak_value = 1.0
        self._current_value = 1.0
        self._prev_day_return = 0.0
        self._new_entries_suspended = False
        self._trading_suspended = False

    def update(self, daily_return: float) -> None:
        """
        Update risk state with today's portfolio return.

        Parameters
        ----------
        daily_return : float
            Today's net portfolio return.
        """
        self._prev_day_return = daily_return
        self._current_value *= (1 + daily_return)
        self._peak_value = max(self._peak_value, self._current_value)

    def check_controls(self) -> tuple[bool, bool]:
        """
        Check circuit breakers based on prior day's return and current drawdown.

        Returns
        -------
        tuple
            (allow_new_entries, allow_existing_positions)
            Both True = normal trading.
            allow_new_entries=False = no new entries.
            allow_existing_positions=False = suspend all (force_flatten mode).
        """
        current_drawdown = self._compute_drawdown()

        # Check daily loss circuit breaker
        if self._prev_day_return < -self.daily_loss_threshold:
            self._new_entries_suspended = True
            logger.debug(
                "Daily loss circuit breaker triggered: %.2f%%",
                self._prev_day_return * 100,
            )
        else:
            # Reset daily suspension (only lasts one day)
            self._new_entries_suspended = False

        # Check drawdown circuit breaker
        if current_drawdown > self.drawdown_suspend_threshold:
            self._trading_suspended = True
            logger.debug(
                "Drawdown circuit breaker triggered: %.2f%%",
                current_drawdown * 100,
            )
        elif self._trading_suspended and current_drawdown <= self.drawdown_resume_threshold:
            self._trading_suspended = False
            logger.debug("Drawdown circuit breaker reset: drawdown=%.2f%%", current_drawdown * 100)

        # Determine what is allowed
        if self._trading_suspended:
            if self.suspend_mode == "force_flatten":
                return False, False  # No new entries, flatten existing
            else:
                return False, True   # No new entries, keep existing

        if self._new_entries_suspended:
            return False, True  # No new entries, keep existing

        return True, True  # Normal trading

    def _compute_drawdown(self) -> float:
        """Compute current drawdown from peak."""
        if self._peak_value <= 0:
            return 0.0
        return (self._peak_value - self._current_value) / self._peak_value

    @property
    def current_drawdown(self) -> float:
        """Current drawdown from peak."""
        return self._compute_drawdown()

    @property
    def is_suspended(self) -> bool:
        """Whether trading is currently suspended."""
        return self._trading_suspended

    @property
    def new_entries_suspended(self) -> bool:
        """Whether new entries are suspended."""
        return self._new_entries_suspended or self._trading_suspended


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """
    Compute drawdown series from daily returns.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.

    Returns
    -------
    pd.Series
        Drawdown series (positive values = drawdown from peak).
    """
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (peak - equity) / peak
    return drawdown


def compute_max_drawdown(returns: pd.Series) -> float:
    """
    Compute maximum drawdown from daily returns.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.

    Returns
    -------
    float
        Maximum drawdown (positive value).
    """
    dd = compute_drawdown_series(returns)
    return float(dd.max())
