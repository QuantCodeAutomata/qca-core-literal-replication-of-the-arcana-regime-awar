# ARCANA Strategy — Experiment Results

**Strategy:** ARCANA Regime-Aware Rolling Cointegration Pairs  
**Full Period:** January 2013 – December 2025  
**Generated:** 2026-05-14

---

## Experiment 1 — Core Literal Replication

### Implementation Branch

| Parameter | Value |
|-----------|-------|
| Selected pairs per year | 10 |
| Signal convention | literal (long spread when Z > 2.0) |
| HMM mode | full_sample_smoothed |
| Regime application | scale_all_open_positions |
| Live weight scheme | equal_dollar |
| Circuit breaker mode | new_entries_only |

### Full Period Performance (2013–2025)

| Metric | Observed | Paper Target | Gap |
|--------|----------|--------------|-----|
| Annualized Return | 1.29% | ~17.35% | −16.06 pp |
| Annualized Volatility | 7.75% | ~6.85% | +0.90 pp |
| Sharpe Ratio | 0.167 | ~2.53 | −2.36 |
| Max Drawdown | 32.08% | ~5.33% | +26.75 pp |
| Beta | −0.030 | ~0.009 | −0.039 |
| Calmar Ratio | 0.040 | N/A | — |
| Win Rate | 41.83% | N/A | — |
| Annualized TC Drag | 1.16% | ~2.58% | −1.42 pp |
| Average Gross Exposure | 90.88% | ~72.3% | +18.58 pp |

### Statistical Tests

| Test | Statistic | p-value | Significant? |
|------|-----------|---------|--------------|
| t-test (one-tailed) | 0.601 | 0.2740 | No |
| Newey-West HAC (5 lags) | 0.585 | 0.2792 | No |
| Lo (2002) Sharpe test | 0.601 | 0.2740 | No |
| Durbin-Watson | 2.067 | N/A | — |
| Ljung-Box Q(20) | 54.259 | 0.0001 | Yes (autocorrelation) |

Bootstrap Sharpe CI (95%): [−0.389, 0.696] — Paper target: [2.24, 3.39]

### Yearly Performance

| Year | Ann Return | Sharpe | Max DD | Positive? |
|------|-----------|--------|--------|-----------|
| 2013 | 27.36% | 2.24 | 6.36% | ✓ |
| 2014 | −8.27% | −1.86 | 9.28% | ✗ |
| 2015 | 1.18% | 0.13 | 10.28% | ✓ |
| 2016 | 6.41% | 0.91 | 3.82% | ✓ |
| 2017 | −1.36% | −0.24 | 6.86% | ✗ |
| 2018 | −2.94% | −0.46 | 6.85% | ✗ |
| 2019 | −8.29% | −1.20 | 8.86% | ✗ |
| 2020 | −9.52% | −2.25 | 10.10% | ✗ |
| 2021 | −5.99% | −0.73 | 11.90% | ✗ |
| 2022 | 2.75% | 0.37 | 10.02% | ✓ |
| 2023 | 5.50% | 0.60 | 5.71% | ✓ |
| 2024 | 14.30% | 1.66 | 4.36% | ✓ |
| 2025 | −4.34% | −0.56 | 7.11% | ✗ |

**Positive years: 6/13** (paper claims all 13 positive)

### In-Sample vs Out-of-Sample

| Metric | Full Period | IS (2013–2020) | OOS (2021–2025) |
|--------|-------------|----------------|-----------------|
| Ann Return | 1.29% | 0.57% | 2.45% |
| Ann Volatility | 7.75% | 7.41% | 8.27% |
| Sharpe Ratio | 0.167 | 0.077 | 0.296 |
| Max Drawdown | 32.08% | 26.51% | 12.82% |
| Beta | −0.030 | −0.012 | −0.057 |

OOS Sharpe (0.296) > IS Sharpe (0.077) — no alpha decay observed.

---

## Experiment 2 — Ambiguity Audit

### Branch Comparison (sorted by distance to paper targets)

| Branch | N Pairs | Signal | Sharpe | Ann Return | Max DD | Beta | Distance |
|--------|---------|--------|--------|-----------|--------|------|----------|
| n10_sigmea_hmm_full_regime_scale_wt_equal | 10 | mean_reversion | −0.457 | −3.13% | 37.22% | 0.022 | 10.50 |
| n10_siglit_hmm_full_regime_scale_wt_hedge | 10 | literal | 0.025 | 0.20% | 33.63% | −0.023 | 11.63 |
| n20_siglit_hmm_full_regime_scale_wt_equal | 20 | literal | 0.058 | 0.49% | 27.96% | −0.032 | 11.94 |
| n10_siglit_hmm_full_regime_scale_wt_equal | 10 | literal | 0.167 | 1.29% | 32.08% | −0.030 | 12.10 |
| n10_siglit_hmm_full_regime_new_e_wt_equal | 10 | literal | 0.168 | 1.30% | 31.79% | −0.031 | 12.15 |
| n20_sigmea_hmm_full_regime_scale_wt_equal | 20 | mean_reversion | −0.426 | −3.39% | 39.76% | 0.032 | 12.46 |

**Key finding:** No branch replicates the paper's reported Sharpe of 2.53. All branches show large drawdowns (27–40%) vs paper's 5.33%. The distance metric is dominated by the max_drawdown term.

### Ambiguity Impact Summary

| Ambiguity | Impact |
|-----------|--------|
| 10 vs 20 pairs | Minor (Sharpe 0.167 vs 0.058 for literal) |
| Signal convention (literal vs mean_reversion) | Moderate (literal +0.167 vs mean_reversion −0.457) |
| Regime application (scale_all vs new_entries_only) | Negligible (0.167 vs 0.168) |
| Weight scheme (equal vs hedge_ratio) | Minor (0.167 vs 0.025) |

---

## Experiment 3 — Pair Selection Diagnostics

### Annual Pair Selection Summary

- **10 pairs selected per year** across all 13 formation years (2013–2025)
- **Total pair-years:** 130 (paper reports 260 for 20 pairs/year)
- Pairs cluster in Healthcare, Energy, and Financials sectors
- Communication Services contributes fewer stable pairs (consistent with paper)

### Formation Window Statistics

| Metric | Typical Range |
|--------|--------------|
| Half-life | 5–80 trading days |
| AR(1) R² | > 0.05 |
| ADF p-value | < 0.05 |
| Quality score (R²/half-life) | Varies by year |

---

## Experiment 4 — HMM Regime Model

### Regime Shares (Full Sample 2010–2025)

| Regime | Observed Share | Paper Target | Gap |
|--------|---------------|--------------|-----|
| Bull | 68.3% | 44.9% | +23.4 pp |
| Neutral | 29.5% | 36.2% | −6.7 pp |
| Crisis | 2.3% | 18.9% | −16.6 pp |

**Key finding:** The Crisis state is severely underrepresented (2.3% vs paper's 18.9%). This is the primary driver of strategy underperformance — the regime overlay fails to de-risk during market downturns.

### State Characteristics

| State | Mean Daily Return | Daily Volatility |
|-------|------------------|-----------------|
| Bull | +0.20% | 0.66% |
| Neutral | −0.02% | 1.36% |
| Crisis | −0.09% | 3.45% |

### Transition Matrix (Daily)

| From\To | Bull | Neutral | Crisis |
|---------|------|---------|--------|
| Bull | 0.993 | 0.007 | 0.000 |
| Neutral | 0.017 | 0.981 | 0.003 |
| Crisis | 0.000 | 0.033 | 0.967 |

---

## Experiment 5 — Trading Engine Evaluation

Results identical to Experiment 1 (same inputs). See Experiment 1 section above.

**Key diagnostics:**
- Average daily TC: 0.0046% → Annualized: 1.16% (paper: ~2.58%)
- Average gross exposure: 90.88% (paper: ~72.3%)
- Regime-conditional Crisis performance: Sharpe 2.55 (but only 2.1% of days)

---

## Experiment 6 — Performance Evaluation & Statistical Inference

Full statistical evaluation of the Experiment 1 return stream.

### Regime-Conditional Performance

| Regime | Days | Share | Mean Daily Return | Ann Return | Ann Vol | Sharpe |
|--------|------|-------|-------------------|-----------|---------|--------|
| Bull | 2292 | 70.1% | +0.010% | 2.46% | 8.22% | 0.30 |
| Neutral | 909 | 27.8% | −0.007% | −1.78% | 6.74% | −0.26 |
| Crisis | 69 | 2.1% | +0.011% | 2.84% | 1.11% | 2.55 |

---

## Root Cause Analysis: Replication Gap

The strategy fails to replicate the paper's reported performance for the following reasons:

### 1. HMM Regime Misclassification (Primary Driver)
The 3-state HMM assigns only 2.3% of days to Crisis (paper: 18.9%). This means:
- The Crisis regime scalar (g=0.0) is almost never applied
- The strategy remains fully exposed during market downturns (2014, 2019, 2020)
- The vol-targeting mechanism cannot compensate for large drawdowns

### 2. Signal Convention Ambiguity
The paper states "open a long spread when Z_t exceeds 2.0" — this is the opposite of standard mean-reversion logic. The literal convention (long spread when Z > 2.0) acts as a momentum strategy on the spread, not mean-reversion. Neither convention produces the paper's reported results.

### 3. Exposure Mismatch
Average gross exposure is 90.88% vs paper's 72.3%. The vol-targeting scalar is frequently at its cap (3.0×) because portfolio volatility is low, amplifying positions beyond the paper's intended level.

### 4. Transaction Cost Underestimation
TC drag of 1.16% vs paper's 2.58% suggests either higher turnover in the paper's implementation or different liquidity classification.

### 5. Paper Internal Inconsistency
The paper reports 260 total pair-years (consistent with 20 pairs/year) in Table 1, but the text states "top 10 pairs." This ambiguity alone changes the strategy's diversification and exposure profile.

---

## Ambiguity Register

| ID | Description | Branches Tested | Impact |
|----|-------------|-----------------|--------|
| A1 | 10 vs 20 pairs per year | Both | Minor |
| A2 | Signal direction (literal vs mean-reversion) | Both | Moderate |
| A3 | HMM full-sample vs causal | Full-sample only | Unknown |
| A4 | Crisis regime: zero all positions vs block new entries | Both | Negligible |
| A5 | Equal-dollar vs hedge-ratio-adjusted weights | Both | Minor |
| A6 | Circuit breaker: suspend entries vs force flatten | Suspend only | Unknown |

---

## Output Files

### Experiment 1
- `exp1_selected_pairs.csv` — Annual selected pairs with diagnostics
- `exp1_regime_labels.csv` — Daily regime labels (Bull/Neutral/Crisis)
- `exp1_portfolio_results.csv` — Daily portfolio P&L decomposition
- `exp1_full_metrics.csv` — Full performance metrics
- `exp1_yearly_metrics.csv` — Annual performance table
- `exp1_is_oos_comparison.csv` — IS/OOS comparison
- `exp1_cumulative_returns.png` — Cumulative return chart
- `exp1_drawdown.png` — Drawdown chart
- `exp1_rolling_sharpe.png` — Rolling 1-year Sharpe
- `exp1_yearly_returns.png` — Annual returns bar chart
- `exp1_regime_timeline.png` — Regime timeline overlay
- `exp1_exposure_pairs.png` — Exposure and open pairs over time
- `reproducibility_report.md` — Full ambiguity documentation

### Experiment 2
- `exp2_branch_comparison.csv` — Branch metrics and distance to paper
- `exp2_sharpe_comparison.png` — Sharpe comparison across branches
- `exp2_distance_to_paper.png` — Distance metric bar chart

### Experiment 3
- `exp3_halflife_distribution.png` — Half-life distribution
- `exp3_sector_distribution.png` — Sector composition of selected pairs
- `exp3_quality_scatter.png` — Quality score scatter plot

### Experiment 4
- `exp4_feature_space.png` — HMM feature space by state
- `exp4_regime_timeline.png` — Regime timeline
- `exp4_posteriors.png` — Posterior state probabilities
- `exp4_regime_shares.png` — Regime share pie chart
- `exp4_spy_returns_by_regime.png` — SPY return distributions by regime

### Experiment 5
- `exp5_cumulative_returns.png` — Cumulative returns
- `exp5_drawdown.png` — Drawdown
- `exp5_rolling_sharpe.png` — Rolling Sharpe
- `exp5_yearly_returns.png` — Annual returns
- `exp5_regime_returns.png` — Return distribution by regime
- `exp5_exposure.png` — Gross exposure over time
- `exp5_tc_drag.png` — Rolling TC drag

### Experiment 6
- `exp6_arcana_full_metrics.csv` — Full metrics table
- `exp6_arcana_yearly_metrics.csv` — Annual metrics
- `exp6_arcana_is_oos.csv` — IS/OOS comparison
- `exp6_arcana_regime_metrics.csv` — Regime-conditional metrics
- `exp6_arcana_cumulative.png` — Cumulative returns with gross/net/SPY
- `exp6_arcana_drawdown.png` — Drawdown chart
- `exp6_arcana_rolling_sharpe.png` — Rolling Sharpe
- `exp6_arcana_yearly_returns.png` — Annual returns
- `exp6_arcana_regime_returns.png` — Regime return distributions
- `exp6_arcana_is_oos.png` — IS vs OOS comparison chart
