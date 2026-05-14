"""
analytics.py
============
Performance metrics and statistical inference for the ARCANA strategy.

Implements:
  - Standard performance metrics (return, vol, Sharpe, drawdown, etc.)
  - One-tailed t-test of mean daily return > 0
  - Newey-West HAC t-test with 5 lags
  - Lo (2002) Sharpe significance test
  - Bootstrap Sharpe confidence interval (10,000 resamples)
  - Durbin-Watson statistic
  - Ljung-Box Q-test at lag 20
  - In-sample / out-of-sample comparison

# Using statsmodels for HAC, Ljung-Box, Durbin-Watson — Context7 confirmed
# Using scipy.stats for t-tests — Context7 confirmed
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.sandwich_covariance import cov_hac_simple

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


def compute_annualized_return(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """
    Compute annualized return as 252 * mean daily return.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    trading_days : int
        Trading days per year.

    Returns
    -------
    float
        Annualized return.
    """
    return float(returns.mean() * trading_days)


def compute_annualized_volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """
    Compute annualized volatility as sqrt(252) * std of daily returns.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    trading_days : int
        Trading days per year.

    Returns
    -------
    float
        Annualized volatility.
    """
    return float(returns.std() * np.sqrt(trading_days))


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> float:
    """
    Compute Sharpe ratio (annualized return / annualized volatility).

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    risk_free_rate : float
        Annual risk-free rate (default 0).
    trading_days : int
        Trading days per year.

    Returns
    -------
    float
        Sharpe ratio.
    """
    ann_return = compute_annualized_return(returns, trading_days)
    ann_vol = compute_annualized_volatility(returns, trading_days)
    if ann_vol <= 0:
        return np.nan
    return (ann_return - risk_free_rate) / ann_vol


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
        Maximum drawdown (positive value, e.g., 0.0533 for -5.33%).
    """
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (peak - equity) / peak
    return float(drawdown.max())


def compute_calmar_ratio(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """
    Compute Calmar ratio = annualized return / max drawdown.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    trading_days : int
        Trading days per year.

    Returns
    -------
    float
        Calmar ratio.
    """
    ann_return = compute_annualized_return(returns, trading_days)
    max_dd = compute_max_drawdown(returns)
    if max_dd <= 0:
        return np.nan
    return ann_return / max_dd


def compute_win_rate(returns: pd.Series) -> float:
    """
    Compute fraction of positive daily returns.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.

    Returns
    -------
    float
        Win rate.
    """
    return float((returns > 0).mean())


def compute_beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Estimate portfolio beta by regressing strategy returns on benchmark returns.

    Parameters
    ----------
    strategy_returns : pd.Series
        Strategy daily returns.
    benchmark_returns : pd.Series
        Benchmark (SPY) daily returns.

    Returns
    -------
    float
        Beta coefficient.
    """
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 10:
        return np.nan

    y = aligned.iloc[:, 0]
    x = sm.add_constant(aligned.iloc[:, 1])
    result = sm.OLS(y, x).fit()
    return float(result.params.iloc[1])


def compute_alpha(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    trading_days: int = TRADING_DAYS,
) -> float:
    """
    Estimate annualized alpha from CAPM regression.

    Parameters
    ----------
    strategy_returns : pd.Series
        Strategy daily returns.
    benchmark_returns : pd.Series
        Benchmark daily returns.
    trading_days : int
        Trading days per year.

    Returns
    -------
    float
        Annualized alpha.
    """
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 10:
        return np.nan

    y = aligned.iloc[:, 0]
    x = sm.add_constant(aligned.iloc[:, 1])
    result = sm.OLS(y, x).fit()
    return float(result.params.iloc[0] * trading_days)


def one_tailed_ttest(returns: pd.Series) -> tuple[float, float]:
    """
    One-tailed t-test: H0: mean daily return <= 0, H1: mean > 0.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.

    Returns
    -------
    tuple
        (t_statistic, p_value_one_tailed)
    """
    clean = returns.dropna()
    t_stat, p_two = stats.ttest_1samp(clean, popmean=0)
    p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
    return float(t_stat), float(p_one)


def newey_west_ttest(returns: pd.Series, n_lags: int = 5) -> tuple[float, float]:
    """
    Newey-West HAC t-test for mean daily return > 0.

    Uses OLS regression of returns on a constant with HAC covariance.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    n_lags : int
        Number of HAC lags (paper specifies 5).

    Returns
    -------
    tuple
        (t_statistic, p_value_one_tailed)
    """
    # Using statsmodels HAC — Context7 confirmed
    clean = returns.dropna()
    x = sm.add_constant(np.ones(len(clean)))
    result = sm.OLS(clean.values, x).fit(cov_type="HAC", cov_kwds={"maxlags": n_lags})
    t_stat = float(result.tvalues[0])
    p_two = float(result.pvalues[0])
    p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
    return t_stat, p_one


def lo_sharpe_test(
    returns: pd.Series,
    trading_days: int = TRADING_DAYS,
) -> tuple[float, float]:
    """
    Lo (2002) Sharpe ratio significance test.

    Tests H0: Sharpe = 0 using the asymptotic distribution of the Sharpe ratio
    under IID returns. The test statistic is SR * sqrt(T) ~ N(0,1).

    Custom implementation — Context7 found no direct library equivalent.
    Reference: Lo, A.W. (2002). The Statistics of Sharpe Ratios.
    Financial Analysts Journal, 58(4), 36-52.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    trading_days : int
        Trading days per year for annualization.

    Returns
    -------
    tuple
        (z_statistic, p_value_one_tailed)
    """
    clean = returns.dropna()
    n = len(clean)
    if n < 2:
        return np.nan, np.nan

    mu = clean.mean()
    sigma = clean.std(ddof=1)

    if sigma <= 0:
        return np.nan, np.nan

    # Daily Sharpe
    sr_daily = mu / sigma

    # Annualized Sharpe
    sr_ann = sr_daily * np.sqrt(trading_days)

    # Lo (2002) test statistic: z = SR_ann * sqrt(T/trading_days)
    # Under IID: z = SR_daily * sqrt(n) ~ N(0, sqrt(1 + SR_daily^2/2))
    # Variance of SR estimator under IID: (1 + SR_daily^2/2) / n
    var_sr = (1 + 0.5 * sr_daily**2) / n
    se_sr_daily = np.sqrt(var_sr)
    z_stat = sr_daily / se_sr_daily

    # Annualized z-statistic
    z_stat_ann = sr_ann / (np.sqrt(trading_days) * se_sr_daily * np.sqrt(trading_days))
    # Simplify: z_stat_ann = sr_daily / se_sr_daily = z_stat (same)

    p_one = float(stats.norm.sf(z_stat))  # one-tailed p-value
    return float(z_stat), p_one


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    trading_days: int = TRADING_DAYS,
    random_seed: int = 42,
) -> tuple[float, float, float]:
    """
    Bootstrap confidence interval for annualized Sharpe ratio.

    Resamples daily returns with replacement.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    n_resamples : int
        Number of bootstrap resamples (paper specifies 10,000).
    confidence_level : float
        Confidence level (default 95%).
    trading_days : int
        Trading days per year.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (sharpe_estimate, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(random_seed)
    clean = returns.dropna().values
    n = len(clean)

    if n < 2:
        return np.nan, np.nan, np.nan

    # Point estimate
    sharpe_est = compute_sharpe_ratio(pd.Series(clean), trading_days=trading_days)

    # Bootstrap
    bootstrap_sharpes = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = rng.choice(clean, size=n, replace=True)
        mu = sample.mean()
        sigma = sample.std(ddof=1)
        if sigma > 0:
            bootstrap_sharpes[i] = (mu / sigma) * np.sqrt(trading_days)
        else:
            bootstrap_sharpes[i] = 0.0

    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(bootstrap_sharpes, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_sharpes, 100 * (1 - alpha / 2)))

    return float(sharpe_est), ci_lower, ci_upper


def durbin_watson_test(returns: pd.Series) -> float:
    """
    Compute Durbin-Watson statistic for serial correlation.

    DW ~ 2 indicates no autocorrelation.
    DW < 2 indicates positive autocorrelation.
    DW > 2 indicates negative autocorrelation.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.

    Returns
    -------
    float
        Durbin-Watson statistic.
    """
    # Using statsmodels durbin_watson — Context7 confirmed
    clean = returns.dropna().values
    return float(durbin_watson(clean))


def ljung_box_test(returns: pd.Series, lags: int = 20) -> tuple[float, float]:
    """
    Ljung-Box Q-test for serial correlation at specified lag.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    lags : int
        Number of lags (paper specifies 20).

    Returns
    -------
    tuple
        (Q_statistic, p_value) at the specified lag.
    """
    # Using statsmodels acorr_ljungbox — Context7 confirmed
    clean = returns.dropna()
    result = acorr_ljungbox(clean, lags=[lags], return_df=True)
    q_stat = float(result["lb_stat"].iloc[-1])
    p_value = float(result["lb_pvalue"].iloc[-1])
    return q_stat, p_value


def compute_full_metrics(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
    trading_days: int = TRADING_DAYS,
    newey_west_lags: int = 5,
    ljung_box_lag: int = 20,
    bootstrap_n: int = 10000,
    bootstrap_seed: int = 42,
) -> dict:
    """
    Compute full set of performance metrics and statistical tests.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    benchmark_returns : pd.Series, optional
        Benchmark daily returns for beta/alpha.
    risk_free_rate : float
        Annual risk-free rate.
    trading_days : int
        Trading days per year.
    newey_west_lags : int
        HAC lags.
    ljung_box_lag : int
        Ljung-Box lag.
    bootstrap_n : int
        Bootstrap resamples.
    bootstrap_seed : int
        Bootstrap seed.

    Returns
    -------
    dict
        Dictionary of all metrics.
    """
    clean = returns.dropna()
    n = len(clean)

    metrics = {
        "n_obs": n,
        "start_date": str(clean.index[0].date()) if n > 0 else None,
        "end_date": str(clean.index[-1].date()) if n > 0 else None,
    }

    # Performance metrics
    metrics["ann_return"] = compute_annualized_return(clean, trading_days)
    metrics["ann_volatility"] = compute_annualized_volatility(clean, trading_days)
    metrics["sharpe_ratio"] = compute_sharpe_ratio(clean, risk_free_rate, trading_days)
    metrics["max_drawdown"] = compute_max_drawdown(clean)
    metrics["calmar_ratio"] = compute_calmar_ratio(clean, trading_days)
    metrics["win_rate"] = compute_win_rate(clean)
    metrics["cumulative_return"] = float((1 + clean).prod() - 1)

    # Beta and alpha
    if benchmark_returns is not None:
        metrics["beta"] = compute_beta(clean, benchmark_returns)
        metrics["alpha_ann"] = compute_alpha(clean, benchmark_returns, trading_days)
    else:
        metrics["beta"] = np.nan
        metrics["alpha_ann"] = np.nan

    # Statistical tests
    t_stat, t_pval = one_tailed_ttest(clean)
    metrics["t_stat"] = t_stat
    metrics["t_pval_one_tailed"] = t_pval

    nw_stat, nw_pval = newey_west_ttest(clean, n_lags=newey_west_lags)
    metrics["nw_t_stat"] = nw_stat
    metrics["nw_pval_one_tailed"] = nw_pval

    lo_z, lo_pval = lo_sharpe_test(clean, trading_days)
    metrics["lo_z_stat"] = lo_z
    metrics["lo_pval_one_tailed"] = lo_pval

    sr_est, sr_ci_lo, sr_ci_hi = bootstrap_sharpe_ci(
        clean, n_resamples=bootstrap_n, trading_days=trading_days, random_seed=bootstrap_seed
    )
    metrics["sharpe_bootstrap_est"] = sr_est
    metrics["sharpe_ci_lower"] = sr_ci_lo
    metrics["sharpe_ci_upper"] = sr_ci_hi

    metrics["durbin_watson"] = durbin_watson_test(clean)

    lb_q, lb_pval = ljung_box_test(clean, lags=ljung_box_lag)
    metrics["ljung_box_q"] = lb_q
    metrics["ljung_box_pval"] = lb_pval

    return metrics


def compute_yearly_metrics(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    trading_days: int = TRADING_DAYS,
) -> pd.DataFrame:
    """
    Compute annual performance metrics.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    benchmark_returns : pd.Series, optional
        Benchmark daily returns.
    trading_days : int
        Trading days per year.

    Returns
    -------
    pd.DataFrame
        Annual metrics table.
    """
    records = []
    for year in sorted(returns.index.year.unique()):
        year_returns = returns[returns.index.year == year]
        if len(year_returns) < 2:
            continue

        row = {
            "year": year,
            "ann_return": compute_annualized_return(year_returns, trading_days),
            "ann_volatility": compute_annualized_volatility(year_returns, trading_days),
            "sharpe_ratio": compute_sharpe_ratio(year_returns, trading_days=trading_days),
            "max_drawdown": compute_max_drawdown(year_returns),
            "win_rate": compute_win_rate(year_returns),
            "n_obs": len(year_returns),
        }

        if benchmark_returns is not None:
            bench_year = benchmark_returns[benchmark_returns.index.year == year]
            row["beta"] = compute_beta(year_returns, bench_year)

        records.append(row)

    return pd.DataFrame(records).set_index("year")


def compute_is_oos_comparison(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    is_end: str = "2020-12-31",
    oos_start: str = "2021-01-01",
    trading_days: int = TRADING_DAYS,
    newey_west_lags: int = 5,
    bootstrap_n: int = 10000,
) -> pd.DataFrame:
    """
    Compute in-sample vs out-of-sample performance comparison.

    Parameters
    ----------
    returns : pd.Series
        Full daily return series.
    benchmark_returns : pd.Series, optional
        Benchmark returns.
    is_end : str
        In-sample end date.
    oos_start : str
        Out-of-sample start date.
    trading_days : int
        Trading days per year.
    newey_west_lags : int
        HAC lags.
    bootstrap_n : int
        Bootstrap resamples.

    Returns
    -------
    pd.DataFrame
        IS/OOS comparison table.
    """
    is_returns = returns.loc[:is_end]
    oos_returns = returns.loc[oos_start:]

    bench_is = benchmark_returns.loc[:is_end] if benchmark_returns is not None else None
    bench_oos = benchmark_returns.loc[oos_start:] if benchmark_returns is not None else None

    is_metrics = compute_full_metrics(
        is_returns, bench_is, trading_days=trading_days,
        newey_west_lags=newey_west_lags, bootstrap_n=bootstrap_n,
    )
    oos_metrics = compute_full_metrics(
        oos_returns, bench_oos, trading_days=trading_days,
        newey_west_lags=newey_west_lags, bootstrap_n=bootstrap_n,
    )
    full_metrics = compute_full_metrics(
        returns, benchmark_returns, trading_days=trading_days,
        newey_west_lags=newey_west_lags, bootstrap_n=bootstrap_n,
    )

    comparison = pd.DataFrame({
        "Full Period": full_metrics,
        "In-Sample (2013-2020)": is_metrics,
        "Out-of-Sample (2021-2025)": oos_metrics,
    })

    return comparison


def compute_regime_conditional_metrics(
    returns: pd.Series,
    regime_labels: pd.Series,
    trading_days: int = TRADING_DAYS,
) -> pd.DataFrame:
    """
    Compute performance metrics conditional on market regime.

    Parameters
    ----------
    returns : pd.Series
        Daily return series.
    regime_labels : pd.Series
        Daily regime labels.
    trading_days : int
        Trading days per year.

    Returns
    -------
    pd.DataFrame
        Regime-conditional metrics.
    """
    aligned = pd.concat([returns, regime_labels], axis=1).dropna()
    aligned.columns = ["return", "regime"]

    records = []
    for regime in ["Bull", "Neutral", "Crisis"]:
        subset = aligned[aligned["regime"] == regime]["return"]
        if len(subset) < 2:
            continue
        records.append({
            "regime": regime,
            "n_days": len(subset),
            "share": len(subset) / len(aligned),
            "mean_daily_return": subset.mean(),
            "ann_return": compute_annualized_return(subset, trading_days),
            "ann_volatility": compute_annualized_volatility(subset, trading_days),
            "sharpe_ratio": compute_sharpe_ratio(subset, trading_days=trading_days),
        })

    return pd.DataFrame(records).set_index("regime")
