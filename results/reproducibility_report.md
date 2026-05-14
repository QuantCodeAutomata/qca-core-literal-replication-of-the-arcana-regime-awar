# ARCANA Strategy Reproducibility Report

## Implementation Branch

This report documents all unresolved ambiguities in the paper and the
implementation choices made in this replication branch.

## Ambiguity Log

### pair_count
**Description**: Paper inconsistently states 10 vs 20 pairs per year
**Branch Used**: 10 pairs (literal text)

### signal_direction
**Description**: Paper says 'long spread when Z > 2' but does not clearly state short rule
**Branch Used**: symmetric: long when Z < -2, short when Z > 2

### hmm_causality
**Description**: Paper implies full-sample HMM (look-ahead bias)
**Branch Used**: full_sample_smoothed

### crisis_regime_handling
**Description**: Paper does not specify whether Crisis zeros existing positions
**Branch Used**: scale_all_open_positions (Crisis=0 zeros all)

### live_weight_scheme
**Description**: Paper does not clearly specify equal-dollar vs hedge-ratio-adjusted
**Branch Used**: equal_dollar

### circuit_breaker_scope
**Description**: Paper does not define whether suspension means new entries only or full liquidation
**Branch Used**: new_entries_only

### universe_point_in_time
**Description**: Paper does not specify point-in-time vs static universe
**Branch Used**: static universe

### adf_lag_selection
**Description**: Paper does not specify ADF lag selection method
**Branch Used**: statsmodels auto (AIC)

## Configuration Summary

- Selected pairs per year: 10
- Signal convention: literal
- HMM mode: full_sample_smoothed
- Regime application: scale_all_open_positions
- Live weight scheme: equal_dollar
- Circuit breaker mode: new_entries_only
