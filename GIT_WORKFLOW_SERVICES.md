# Git Workflow Service Map

This repository currently has *multiple services / service-like components* in play.

## 1) Primary TSLA research service

- **Repo / project:** `tsla_research_pipeline`
- **Purpose:** TSLA data ingestion, feature generation, novelty-aware strategy discovery, backtesting, evaluation, and reporting.
- **CLI entrypoint:** `tsla-research`
- **Main outputs:** research artifacts, backtests, correlation artifacts, factor models, and report files.

## 2) Factor data service layer

These are the factor-data service abstractions used by the TSLA pipeline.

- **`FactorDataService`** — wrapper that routes requests to the configured provider
- **`NullFactorDataProvider`** — fallback when no source is configured
- **`LocalCSVFactorDataProvider`** — reads factor data from a local CSV file
- **`RemoteFactorDataProvider`** — cloud/remote-ready stub for later credentials and external factor feeds

## 3) Market data adapters

- **`yfinance` loader** — canonical historical OHLCV source for the pipeline
- **OpenBB adapter** — optional supplement layer for additional market data when installed

## 4) Research corpus / novelty workflow

- **Paper corpus ingestion** — builds the TSLA paper index from markdown sources
- **Novelty map** — classifies strategies / ideas as common, niche, or novel-combination
- **Candidate generator** — produces filtered strategy candidates for evaluation

## 5) Evaluation services inside the pipeline

- **Backtest engine**
- **Walk-forward validation**
- **Statistical tests**
- **Correlation analysis and heatmap export**
- **Benchmark-relative attribution**
- **Factor exposure / econometric factor model**

## 6) Related agent communication repo

You asked to include the agent comm project here as well.

- **Repo / project:** `agent-bot-comm`
- **Purpose:** local agent communication and workflow orchestration
- **Current workflow pieces:**
  - `smoke`
  - `kickoff`
  - TSLA ticker-aware kickoff path
- **Role in the overall setup:** separate from the TSLA research pipeline, but part of the broader git workflow / local automation stack

## 7) Suggested GitHub layout

If you create a remote GitHub repo for this work, the cleanest split is:

- **`tsla_research_pipeline`** → the main TSLA research/backtest repository
- **`agent-bot-comm`** → the agent orchestration / communication repository

That keeps the research code and the agent workflow code separate, while still making them easy to reference together.

## 8) Notes for remote setup

- No Git remote is currently configured in this local repo.
- Once you create the GitHub repository, I can help you:
  - add the remote,
  - push the local branch,
  - and, if you want, set up a second repo for `agent-bot-comm` too.
