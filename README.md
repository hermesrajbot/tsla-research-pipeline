# TSLA Research Pipeline

A production-ready scaffold for TSLA research and backtesting.

## What is included

- Daily OHLCV ingestion from `yfinance`
- Optional, lazy OpenBB adapter for supplementary data
- Feature and label generation
- A simple strategy registry with novelty metadata
- A vectorized long/flat/short backtest engine with costs
- Return and correlation evaluation utilities
- A CLI that pulls data, builds features, runs a baseline backtest, and exports a compact report
- Offline test coverage using synthetic data

## Install

```bash
pip install -e .
```

## Run the pipeline

```bash
tsla-research --ticker TSLA --output-dir ./outputs/tsla_run
```

Optional arguments:

- `--start YYYY-MM-DD`
- `--end YYYY-MM-DD`
- `--benchmark SPY`
- `--cost-bps 5`
- `--slippage-bps 5`

## Outputs

The CLI writes the following artifacts into the output directory:

- `data/ohlcv.csv`
- `data/features.csv`
- `data/labels.csv`
- `data/signals.csv`
- `backtest/equity_curve.csv`
- `backtest/trades.csv`
- `report/summary.json`
- `report/summary.md`

## Notes

- OpenBB is optional. If it is not installed, the pipeline falls back gracefully.
- The initial strategy is intentionally simple and is meant to be extended later.
- Tests are designed to pass offline.
