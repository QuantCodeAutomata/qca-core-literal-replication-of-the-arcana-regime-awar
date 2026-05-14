# ARCANA: Regime-Aware Rolling Cointegration Pairs Strategy

Core literal replication of the ARCANA strategy: annual same-sector rolling cointegration pair selection on S&P 100 stocks, 3-state HMM market regime classification from SPY features, daily spread z-score trading, regime-based scaling, volatility targeting, transaction costs, and portfolio-level circuit breakers over January 2013 to December 2025.

## Strategy Overview

The ARCANA strategy combines:
1. **Annual Pair Selection**: Rolling 3-year cointegration screening of same-sector S&P 100 pairs
2. **HMM Regime Classification**: 3-state Gaussian HMM (Bull/Neutral/Crisis) from SPY features
3. **Z-Score Trading**: 60-day trailing z-score signals with entry/exit/stop thresholds
4. **Regime Scaling**: Position sizes scaled by regime (Bull=1.0, Neutral=0.7, Crisis=0.0)
5. **Volatility Targeting**: 10% annualized target with 60-day lookback
6. **Transaction Costs**: 5 bps (liquid) or 15 bps (illiquid) per side
7. **Circuit Breakers**: Daily loss >2% and drawdown >8% triggers

## Repository Structure

```
├── data/                    # Cached price data
├── src/                     # Core implementation
│   ├── data_loader.py       # Massive API data download
│   ├── universe_builder.py  # Sector-based pair universe
│   ├── pair_selector.py     # Annual cointegration + OU filtering
│   ├── hmm_regime.py        # 3-state Gaussian HMM
│   ├── signal_engine.py     # Z-score signal generation
│   ├── portfolio_engine.py  # Position sizing and P&L
│   ├── cost_model.py        # Transaction costs
│   ├── risk_controls.py     # Circuit breakers
│   ├── analytics.py         # Performance metrics and tests
│   └── reporting.py         # Charts and tables
├── exp/                     # Experiment scripts
│   ├── exp_1_core_replication.py
│   ├── exp_2_ambiguity_audit.py
│   ├── exp_3_pair_selection.py
│   ├── exp_4_hmm_regime.py
│   ├── exp_5_trading_engine.py
│   └── exp_6_performance_evaluation.py
├── tests/                   # pytest tests
├── results/                 # Output artifacts
│   └── RESULTS.md           # Summary of findings
├── config.yaml              # Strategy configuration
└── run_all_experiments.py   # Master run script
```

## Setup

### Prerequisites

```bash
pip install -r requirements.txt
```

### Environment Variables

```bash
export MASSIVE_TOKEN=your_massive_api_key
```

## Running Experiments

### Run All Experiments

```bash
python run_all_experiments.py
```

### Run Individual Experiments

```bash
# Core replication
python exp/exp_1_core_replication.py

# Pair selection validation
python exp/exp_3_pair_selection.py

# HMM regime model
python exp/exp_4_hmm_regime.py
```

### Run Tests

```bash
pytest tests/ -v
```

## Configuration

All strategy parameters are in `config.yaml`. Key ambiguities are documented:

| Ambiguity | Paper | Branch Used |
|-----------|-------|-------------|
| Pair count | 10 vs 20 | 10 (literal text) |
| Signal direction | Unclear | Symmetric (long when Z<-2, short when Z>2) |
| HMM mode | Implied full-sample | Full-sample smoothed |
| Crisis handling | Unclear | Zeros all positions |
| Weight scheme | Unclear | Equal dollar |
| Circuit breaker | Unclear | New entries only |

## Expected Results

| Metric | Paper Target | Notes |
|--------|-------------|-------|
| Annualized Return | ~17.35% | Net of costs |
| Annualized Volatility | ~6.85% | |
| Sharpe Ratio | ~2.53 | |
| Max Drawdown | ~-5.33% | |
| Beta | ~0.009 | Market neutral |
| TC Drag | ~2.58% | Annualized |

## Experiments

- **exp_1**: Core literal replication (full pipeline)
- **exp_2**: Ambiguity audit (sensitivity to design choices)
- **exp_3**: Pair selection validation (standalone)
- **exp_4**: HMM regime model (standalone)
- **exp_5**: Trading engine evaluation
- **exp_6**: Performance evaluation and statistical tests

## Libraries Used

- `statsmodels`: OLS, ADF, Newey-West HAC, Ljung-Box, Durbin-Watson
- `hmmlearn`: Gaussian HMM for regime classification
- `scipy`: Statistical tests
- `pandas`, `numpy`: Data handling
- `matplotlib`, `seaborn`: Visualization
- `massive`: Data download
