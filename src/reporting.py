"""
reporting.py
============
Publication-style charts and tables for the ARCANA strategy.

Generates:
  - Cumulative return chart
  - Drawdown chart
  - Rolling Sharpe chart
  - Regime-conditional return distributions
  - Performance summary tables
  - Yearly performance tables
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

logger = logging.getLogger(__name__)

# Style settings
sns.set_theme(style="whitegrid", palette="muted")
FIGURE_DPI = 150
FIGURE_SIZE = (12, 6)


def save_figure(fig: plt.Figure, path: str, dpi: int = FIGURE_DPI) -> None:
    """Save figure to file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def plot_cumulative_returns(
    returns_dict: dict[str, pd.Series],
    title: str = "Cumulative Returns",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot cumulative returns for multiple strategies.

    Parameters
    ----------
    returns_dict : dict
        Strategy name -> daily return series.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    for name, returns in returns_dict.items():
        cum_returns = (1 + returns).cumprod() - 1
        ax.plot(cum_returns.index, cum_returns.values * 100, label=name, linewidth=1.5)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    ax.grid(True, alpha=0.3)

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_drawdown(
    returns: pd.Series,
    title: str = "Portfolio Drawdown",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot drawdown series.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (peak - equity) / peak * 100

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.fill_between(drawdown.index, -drawdown.values, 0, alpha=0.6, color="red", label="Drawdown")
    ax.plot(drawdown.index, -drawdown.values, color="darkred", linewidth=0.8)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    title: str = "Rolling 1-Year Sharpe Ratio",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot rolling Sharpe ratio.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    window : int
        Rolling window in trading days.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    rolling_mean = returns.rolling(window=window).mean()
    rolling_std = returns.rolling(window=window).std()
    rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(252)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, color="steelblue", linewidth=1.5)
    ax.axhline(y=0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axhline(y=1, color="green", linestyle="--", linewidth=0.8, alpha=0.5, label="SR=1")
    ax.axhline(y=2, color="orange", linestyle="--", linewidth=0.8, alpha=0.5, label="SR=2")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling Sharpe Ratio")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_regime_returns(
    returns: pd.Series,
    regime_labels: pd.Series,
    title: str = "Return Distribution by Regime",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot return distributions by regime.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    regime_labels : pd.Series
        Daily regime labels.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    aligned = pd.concat([returns, regime_labels], axis=1).dropna()
    aligned.columns = ["return", "regime"]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    colors = {"Bull": "green", "Neutral": "blue", "Crisis": "red"}
    for regime, color in colors.items():
        subset = aligned[aligned["regime"] == regime]["return"] * 100
        if len(subset) > 1 and subset.std() > 0:
            try:
                subset.plot.kde(ax=ax, label=f"{regime} (n={len(subset)})", color=color, linewidth=1.5)
            except Exception:
                # Fall back to histogram if KDE fails
                ax.hist(subset, bins=30, density=True, alpha=0.4, color=color,
                        label=f"{regime} (n={len(subset)})")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_regime_timeline(
    regime_labels: pd.Series,
    returns: Optional[pd.Series] = None,
    title: str = "Market Regime Timeline",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot regime timeline with optional equity curve overlay.

    Parameters
    ----------
    regime_labels : pd.Series
        Daily regime labels.
    returns : pd.Series, optional
        Daily return series for equity curve overlay.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Regime timeline
    ax1 = axes[0]
    regime_colors = {"Bull": "green", "Neutral": "blue", "Crisis": "red"}
    regime_numeric = regime_labels.map({"Bull": 1, "Neutral": 0.5, "Crisis": 0})

    for regime, color in regime_colors.items():
        mask = regime_labels == regime
        ax1.fill_between(
            regime_labels.index,
            0, 1,
            where=mask,
            alpha=0.4,
            color=color,
            label=regime,
        )

    ax1.set_ylabel("Regime")
    ax1.set_yticks([])
    ax1.legend(loc="upper right")
    ax1.set_title(title, fontsize=14, fontweight="bold")

    # Equity curve
    ax2 = axes[1]
    if returns is not None:
        cum_returns = (1 + returns).cumprod() - 1
        ax2.plot(cum_returns.index, cum_returns.values * 100, color="steelblue", linewidth=1.5)
        ax2.set_ylabel("Cumulative Return (%)")
    else:
        ax2.set_visible(False)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_yearly_returns(
    yearly_metrics: pd.DataFrame,
    title: str = "Annual Returns",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot annual returns bar chart.

    Parameters
    ----------
    yearly_metrics : pd.DataFrame
        Annual metrics with 'ann_return' column.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    years = yearly_metrics.index
    returns = yearly_metrics["ann_return"] * 100
    colors = ["green" if r >= 0 else "red" for r in returns]

    ax.bar(years, returns, color=colors, alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.axhline(y=0, color="black", linewidth=0.8)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Annual Return (%)")
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45)
    ax.grid(True, alpha=0.3, axis="y")

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_hmm_features(
    features: pd.DataFrame,
    regime_labels: pd.Series,
    title: str = "HMM Feature Space by Regime",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Scatter plot of HMM features colored by regime.

    Parameters
    ----------
    features : pd.DataFrame
        Feature matrix with columns ['weighted_return', 'realized_vol'].
    regime_labels : pd.Series
        Daily regime labels.
    title : str
        Plot title.
    output_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
    """
    aligned = pd.concat([features, regime_labels], axis=1).dropna()

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = {"Bull": "green", "Neutral": "blue", "Crisis": "red"}
    for regime, color in colors.items():
        subset = aligned[aligned["regime"] == regime]
        ax.scatter(
            subset.iloc[:, 0],
            subset.iloc[:, 1],
            c=color,
            label=regime,
            alpha=0.3,
            s=5,
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Weighted SPY Return (2.5 * r_SPY)")
    ax.set_ylabel("20-Day Realized Volatility")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if output_path:
        save_figure(fig, output_path)

    return fig


def format_metrics_table(metrics: dict) -> pd.DataFrame:
    """
    Format metrics dictionary into a display table.

    Parameters
    ----------
    metrics : dict
        Metrics dictionary from compute_full_metrics.

    Returns
    -------
    pd.DataFrame
        Formatted table.
    """
    display_map = {
        "n_obs": ("Observations", "{:.0f}"),
        "ann_return": ("Annualized Return", "{:.2%}"),
        "ann_volatility": ("Annualized Volatility", "{:.2%}"),
        "sharpe_ratio": ("Sharpe Ratio", "{:.3f}"),
        "max_drawdown": ("Max Drawdown", "{:.2%}"),
        "calmar_ratio": ("Calmar Ratio", "{:.3f}"),
        "win_rate": ("Win Rate", "{:.2%}"),
        "beta": ("Beta (vs SPY)", "{:.4f}"),
        "alpha_ann": ("Alpha (Annualized)", "{:.2%}"),
        "t_stat": ("t-Statistic (one-tailed)", "{:.3f}"),
        "t_pval_one_tailed": ("t-Test p-value", "{:.4f}"),
        "nw_t_stat": ("Newey-West t-Stat (5 lags)", "{:.3f}"),
        "nw_pval_one_tailed": ("Newey-West p-value", "{:.4f}"),
        "lo_z_stat": ("Lo (2002) z-Stat", "{:.3f}"),
        "lo_pval_one_tailed": ("Lo (2002) p-value", "{:.4f}"),
        "sharpe_ci_lower": ("Sharpe CI Lower (95%)", "{:.3f}"),
        "sharpe_ci_upper": ("Sharpe CI Upper (95%)", "{:.3f}"),
        "durbin_watson": ("Durbin-Watson", "{:.4f}"),
        "ljung_box_q": ("Ljung-Box Q (lag 20)", "{:.3f}"),
        "ljung_box_pval": ("Ljung-Box p-value", "{:.4f}"),
    }

    rows = []
    for key, (label, fmt) in display_map.items():
        val = metrics.get(key, np.nan)
        try:
            formatted = fmt.format(val) if not pd.isna(val) else "N/A"
        except (TypeError, ValueError):
            formatted = str(val)
        rows.append({"Metric": label, "Value": formatted})

    return pd.DataFrame(rows).set_index("Metric")


def generate_reproducibility_report(
    config: dict,
    output_path: str = "results/reproducibility_report.md",
) -> str:
    """
    Generate a markdown reproducibility report listing all ambiguities.

    Parameters
    ----------
    config : dict
        Strategy configuration.
    output_path : str
        Path to save report.

    Returns
    -------
    str
        Report content.
    """
    lines = [
        "# ARCANA Strategy Reproducibility Report",
        "",
        "## Implementation Branch",
        "",
        "This report documents all unresolved ambiguities in the paper and the",
        "implementation choices made in this replication branch.",
        "",
        "## Ambiguity Log",
        "",
    ]

    ambiguities = config.get("reproducibility", {}).get("ambiguities", [])
    for amb in ambiguities:
        lines.append(f"### {amb['id']}")
        lines.append(f"**Description**: {amb['description']}")
        lines.append(f"**Branch Used**: {amb['branch_used']}")
        lines.append("")

    lines.extend([
        "## Configuration Summary",
        "",
        f"- Selected pairs per year: {config.get('pair_selection', {}).get('selected_pairs_per_year', 10)}",
        f"- Signal convention: {config.get('signal', {}).get('signal_convention', 'literal')}",
        f"- HMM mode: {config.get('hmm', {}).get('hmm_mode', 'full_sample_smoothed')}",
        f"- Regime application: {config.get('sizing', {}).get('regime_application_mode', 'scale_all_open_positions')}",
        f"- Live weight scheme: {config.get('sizing', {}).get('live_weight_scheme', 'equal_dollar')}",
        f"- Circuit breaker mode: {config.get('risk', {}).get('suspend_mode', 'new_entries_only')}",
        "",
    ])

    report = "\n".join(lines)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)

    logger.info("Saved reproducibility report: %s", output_path)
    return report
