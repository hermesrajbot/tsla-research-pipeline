# Claude Code Implementation Prompt: TSLA Research Pipeline Next Phase

You are working in `/opt/data/home/tsla_research_pipeline`.

## Goal
Extend the existing TSLA research/backtest scaffold into a *strategy discovery and evaluation system* that uses the existing paper corpus and produces genuinely novel TSLA strategy candidates, then evaluates them with rigorous quantitative and qualitative analysis.

This is **not** a request to clone online strategies. Any candidate strategy must be either:
- a novel combination of academic primitives, or
- a TSLA-specific adaptation that is meaningfully different from public/common strategies.

## Current repo state
The scaffold already exists and currently passes tests. Key files already present:

- `pyproject.toml`
- `README.md`
- `tsla_research/__init__.py`
- `tsla_research/config.py`
- `tsla_research/cli.py`
- `tsla_research/data/yfinance_loader.py`
- `tsla_research/data/openbb_loader.py`
- `tsla_research/features/signals.py`
- `tsla_research/features/labels.py`
- `tsla_research/strategy/registry.py`
- `tsla_research/backtest/engine.py`
- `tsla_research/eval/metrics.py`
- `tsla_research/eval/correlation.py`
- `tsla_research/reports/export.py`
- tests under `tests/`

There is also a research package with the paper corpus and architecture notes at:

- `/opt/data/tsla_research_package/00_executive_summary.md`
- `/opt/data/tsla_research_package/01_paper_corpus.md`
- `/opt/data/tsla_research_package/02_novelty_cross_reference.md`
- `/opt/data/tsla_research_package/03_data_plan_yfinance_openbb.md`
- `/opt/data/tsla_research_package/04_strategy_ideation.md`
- `/opt/data/tsla_research_package/05_backtest_evaluation_plan.md`
- `/opt/data/tsla_research_package/06_claude_code_handoff.md`

## What to build next

### Phase 1 — Paper corpus ingestion and strategy primitive registry
Create a machine-readable corpus index from the existing markdown paper list.

**Recommended files:**
- `tsla_research/research/paper_corpus.py`
- `tsla_research/research/novelty_map.py`
- `tsla_research/research/__init__.py`
- `data/papers/` or `artifacts/papers/` for derived JSON outputs

**Requirements:**
- Parse the paper corpus into a structured list with fields like:
  - title
  - authors / institution if available
  - source
  - year
  - research theme
  - key primitive(s)
  - likely strategy relevance
  - novelty tag (`common`, `niche`, `novel-combination`)
- Create a primitive taxonomy for strategy construction, e.g.:
  - momentum / trend
  - event surprise
  - attention / narrative
  - options / skew / implied-volatility
  - fundamentals / revisions
  - regime filters
  - seasonality / calendar
  - cross-sectional ranking
  - lead-lag / supply-chain proxies
- Build a novelty filter that rejects candidates that are obviously public/common strategy clones.
- Add a structured artifact export to JSON/Markdown so Claude Code can inspect what was parsed.

### Phase 2 — Strategy generation engine
Create a strategy factory that turns paper primitives into candidate TSLA strategies.

**Recommended files:**
- `tsla_research/strategy/candidates.py`
- `tsla_research/strategy/generator.py`
- `tsla_research/strategy/filters.py`

**Requirements:**
- Candidate strategies must be expressed as declarative specs, not hard-coded one-offs.
- Each strategy should have:
  - `name`
  - `description`
  - `primitive_sources`
  - `novelty_tag`
  - `expected_behavior`
  - `entry_rule`
  - `exit_rule`
  - `risk_controls`
  - `parameter grid`
- Generate only candidates that are *novel or novel-combination*.
- Include at least a few TSLA-specific examples built from the corpus, for instance:
  - attention vs. fundamental surprise disagreement
  - delivery surprise + regime filter
  - options-skew + news sentiment divergence
  - post-event drift with policy/earnings gating
  - lead-lag signal based on related EV/supplier/attention proxies
- Do **not** output “plain momentum”, “simple RSI”, or other generic internet strategies as final candidates. Those are allowed only as baseline controls.

### Phase 3 — Data expansion and feature plumbing
Extend the data layer so it can support richer strategy evaluation.

**Recommended files:**
- `tsla_research/data/openbb_loader.py`
- `tsla_research/data/features_io.py` (if needed)
- `tsla_research/features/advanced.py`

**Requirements:**
- Keep `yfinance` as the primary historical price source.
- Keep OpenBB optional and lazy-imported.
- Expose a clean interface for supplementary data such as:
  - fundamentals
  - analyst revisions
  - options / implied volatility / skew if available
  - news / headlines / sentiment if available
  - corporate events / earnings dates
- Ensure the pipeline still runs if OpenBB is not installed.

### Phase 4 — Backtesting and statistical evaluation
Deepen the backtest and evaluation stack.

**Recommended files:**
- `tsla_research/backtest/engine.py`
- `tsla_research/backtest/walk_forward.py`
- `tsla_research/eval/stat_tests.py`
- `tsla_research/eval/exposures.py`
- `tsla_research/eval/plots.py`

**Requirements:**
- Walk-forward / rolling-window validation.
- Long, short, and flat states.
- Transaction costs and slippage.
- Per-trade logging and attribution.
- Statistical tests / validation, including where feasible:
  - bootstrap confidence intervals
  - t-statistics
  - Sharpe / Sortino / CAGR / Calmar / max drawdown
  - hit rate / payoff ratio
  - turnover / holding period
  - multiple-testing awareness
  - correlation of candidate signals to each other and to benchmark exposures
- Produce correlation matrices and heatmap-ready outputs for candidate strategies and feature families.
- Add factor exposure checks if benchmark/factor series are available.

### Phase 5 — Reporting and exports
Improve the reporting layer so the project can produce human-readable outputs.

**Recommended files:**
- `tsla_research/reports/export.py`
- `tsla_research/reports/templates/` if needed

**Requirements:**
- Export JSON and Markdown summaries for each run.
- Include a section for:
  - quantitative metrics
  - qualitative interpretation
  - strategy novelty assessment
  - failure modes / invalidation triggers
  - what to test next
- Include a report section that explicitly says whether the strategy is:
  - common
  - niche
  - novel-combination
  - rejected as a clone

### Phase 6 — CLI upgrades
Extend the CLI so a user can run strategy discovery and evaluation from the command line.

**Recommended file:**
- `tsla_research/cli.py`

**Requirements:**
- Support selecting:
  - ticker (default TSLA)
  - date range
  - output directory
  - strategy family / candidate ID
  - benchmark ticker
  - cost and slippage assumptions
- Add a mode for:
  - building the corpus index
  - generating candidate strategies
  - running backtests
  - exporting reports

## Guardrails
- Do not propose a strategy that is simply a known public strategy with a new label.
- If a strategy is too close to a common public pattern, mark it as rejected or baseline-only.
- Use the paper corpus as the main idea source.
- Prefer institutional / professor / working-paper sources over retail blogs.
- Keep the implementation modular so Claude Code can continue from it.
- Keep tests offline where possible.
- No secrets, tokens, or credentials.

## Suggested implementation order
1. Read the current scaffold and tests.
2. Add corpus parsing and novelty mapping.
3. Add strategy candidate generation with novelty filters.
4. Add walk-forward evaluation and richer stats.
5. Add plots / correlation exports.
6. Add CLI commands for discovery and evaluation.
7. Add or update tests.
8. Run the full test suite and a TSLA smoke run.

## Acceptance criteria
- The repo still tests cleanly.
- New code is typed and modular.
- Candidate strategies are traceable back to paper primitives.
- Novelty tags are explicit.
- Backtests produce quantitative outputs and correlation analysis.
- The CLI can run end-to-end for TSLA.

## Verification commands
Run from `/opt/data/home/tsla_research_pipeline`:

```bash
uv run pytest -q
uv run tsla-research --ticker TSLA --start 2024-01-01 --end 2024-03-01 --output-dir /tmp/tsla_research_smoke
```

## Deliverable expectation
When finished, provide:
- the files changed
- the strategy candidates added
- the evaluation metrics generated
- any known limitations or next steps
