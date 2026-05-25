from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, cast

import pandas as pd

from tsla_research.backtest.engine import BacktestResult, run_backtest
from tsla_research.backtest.walk_forward import run_walk_forward_validation
from tsla_research.config import PipelineConfig
from tsla_research.data.openbb_loader import OpenBBSnapshot, load_supplementary_data
from tsla_research.data.factor_data import FactorDataProvider, FactorDataService
from tsla_research.data.yfinance_loader import (
    YFinanceError,
    download_benchmark_ohlcv,
    download_daily_ohlcv,
)
from tsla_research.eval.correlation import correlation_matrix, export_correlation_artifacts, signal_benchmark_correlation
from tsla_research.eval.exposures import benchmark_relative_attribution
from tsla_research.eval.factor_model import fit_factor_model
from tsla_research.eval.stat_tests import evaluate_statistical_tests
from tsla_research.eval.metrics import evaluate_backtest, safe_round_metrics
from tsla_research.features.labels import build_forward_returns
from tsla_research.features.signals import build_feature_frame, generate_candidate_signals
from tsla_research.reports.export import export_summary
from tsla_research.research.paper_corpus import (
    CORPUS_ROOT,
    build_corpus_index,
    build_novelty_summary,
    save_corpus_artifacts,
)
from tsla_research.strategy.generator import (
    build_candidate_artifacts,
    generate_candidate_strategies,
    save_candidate_artifacts,
)
from tsla_research.strategy.registry import DEFAULT_REGISTRY, StrategySpec


PriceLoader = Callable[[str, str | None, str | None], pd.DataFrame]
BenchmarkLoader = Callable[[str, str | None, str | None], pd.DataFrame]
OpenBBLoader = Callable[[str], OpenBBSnapshot]


def _strategy_payload(strategy: StrategySpec) -> dict[str, object]:
    return {
        "name": strategy.name,
        "description": strategy.description,
        "novelty_tag": strategy.novelty_tag.value,
        "primitives": list(strategy.primitives),
        "public_clone_like": strategy.public_clone_like,
        "is_research_eligible": strategy.is_research_eligible(),
        "tags": list(strategy.tags),
        "metadata": strategy.metadata,
    }


def _artifact_payload(paths: dict[str, Path]) -> dict[str, str]:
    return {key: str(value) for key, value in paths.items()}


def _candidate_summary(candidates) -> dict[str, object]:
    return {
        "allowed_count": len(candidates.allowed),
        "rejected_count": len(candidates.rejected),
        "allowed_names": [candidate.name for candidate in candidates.allowed],
        "rejected_names": [candidate.name for candidate in candidates.rejected],
        "allowed_tags": [candidate.novelty_tag.value for candidate in candidates.allowed],
        "rejected_tags": [candidate.novelty_tag.value for candidate in candidates.rejected],
    }


def _default_walk_forward_params(length: int) -> dict[str, int]:
    test_size = max(5, length // 6)
    train_size = max(test_size * 2, length // 2)
    if train_size + test_size >= length:
        train_size = max(5, length - test_size - 1)
    gap = 1 if length >= 15 else 0
    step_size = test_size
    return {
        "train_size": max(train_size, 5),
        "test_size": max(test_size, 5),
        "step_size": max(step_size, 1),
        "gap": gap,
    }


def _corpus_summary(index, artifacts: dict[str, Path]) -> dict[str, object]:
    return {
        "paper_count": len(index.entries),
        "novelty_summary": index.novelty_summary(),
        "primitive_summary": index.primitive_summary(),
        "artifacts": _artifact_payload(artifacts),
    }


def run_pipeline(
    config: PipelineConfig,
    *,
    price_loader: PriceLoader = download_daily_ohlcv,
    benchmark_loader: BenchmarkLoader = download_benchmark_ohlcv,
    openbb_loader: OpenBBLoader = load_supplementary_data,
    corpus_root: str | Path = CORPUS_ROOT,
    factor_provider: FactorDataProvider | None = None,
) -> dict[str, object]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data").mkdir(exist_ok=True)
    (output_dir / "backtest").mkdir(exist_ok=True)
    (output_dir / "report").mkdir(exist_ok=True)

    price_frame = price_loader(config.ticker, config.start, config.end)
    benchmark_frame: pd.DataFrame | None = None
    benchmark_error: str | None = None
    try:
        benchmark_frame = benchmark_loader(config.benchmark_ticker, config.start, config.end)
    except Exception as exc:  # pragma: no cover - network/provider dependent
        benchmark_error = str(exc)

    openbb_snapshot = openbb_loader(config.ticker)

    feature_frame = build_feature_frame(price_frame)
    candidate_signals = generate_candidate_signals(feature_frame)
    labels = build_forward_returns(price_frame["close"], horizons=config.label_horizons)

    strategy = DEFAULT_REGISTRY.get("baseline_momentum")
    signal = candidate_signals["baseline_signal"]
    backtest_result: BacktestResult = run_backtest(
        price_frame,
        signal,
        cost_bps=config.cost_bps,
        slippage_bps=config.slippage_bps,
        initial_capital=config.initial_capital,
        allow_short=config.allow_short,
    )
    metrics = safe_round_metrics(evaluate_backtest(backtest_result))
    statistical_tests = safe_round_metrics(evaluate_statistical_tests(backtest_result, bootstrap_samples=500, seed=42))
    walk_forward_params = _default_walk_forward_params(len(price_frame))
    walk_forward_summary = run_walk_forward_validation(
        price_frame,
        signal,
        cost_bps=config.cost_bps,
        slippage_bps=config.slippage_bps,
        initial_capital=config.initial_capital,
        allow_short=config.allow_short,
        **walk_forward_params,
    )

    analysis_frame = candidate_signals.join(
        feature_frame[["momentum_20", "trend_spread_20_60"]],
        how="left",
    )
    analysis_frame = analysis_frame.join(backtest_result.equity_curve[["strategy_return"]], how="left")
    if benchmark_frame is not None and not benchmark_frame.empty:
        benchmark_returns = benchmark_frame["close"].pct_change().rename("benchmark_return")
        analysis_frame = analysis_frame.join(benchmark_returns, how="left")

    if factor_provider is not None:
        factor_names = config.metadata.get("factor_columns") if isinstance(config.metadata, dict) else None
        if isinstance(factor_names, (list, tuple)):
            factor_service = FactorDataService(provider=factor_provider)
            factor_frame = factor_service.fetch(list(factor_names), start=config.start, end=config.end)
            if not factor_frame.empty:
                analysis_frame = analysis_frame.join(factor_frame, how="left")

    corr_matrix = correlation_matrix(analysis_frame)
    correlation_artifacts = export_correlation_artifacts(
        output_dir / "report",
        analysis_frame,
        name="correlation_matrix",
    )
    strategy_returns = backtest_result.equity_curve["strategy_return"].rename("strategy_return")
    factor_cols = [col for col in candidate_signals.columns]
    if "benchmark_return" in analysis_frame.columns:
        factor_cols = [*factor_cols, "benchmark_return"]
    factor_model = fit_factor_model(
        analysis_frame,
        target_col="strategy_return",
        factor_cols=factor_cols,
    )
    benchmark_relative = None
    if "benchmark_return" in analysis_frame.columns:
        benchmark_relative = benchmark_relative_attribution(
            strategy_returns,
            analysis_frame["benchmark_return"],
        )
    benchmark_corr = None
    if "benchmark_return" in analysis_frame.columns:
        benchmark_corr = signal_benchmark_correlation(
            candidate_signals,
            analysis_frame["benchmark_return"],
        )

    price_frame.to_csv(output_dir / "data" / "ohlcv.csv")
    feature_frame.to_csv(output_dir / "data" / "features.csv")
    labels.to_csv(output_dir / "data" / "labels.csv")
    candidate_signals.to_csv(output_dir / "data" / "signals.csv")
    backtest_result.equity_curve.to_csv(output_dir / "backtest" / "equity_curve.csv")
    backtest_result.trades.to_csv(output_dir / "backtest" / "trades.csv", index=False)

    corpus_index = build_corpus_index(corpus_root)
    corpus_artifacts = save_corpus_artifacts(output_dir, corpus_index)
    candidate_set = generate_candidate_strategies(corpus_root)
    candidate_artifacts = save_candidate_artifacts(output_dir, candidate_set, corpus_index=corpus_index)
    novelty_assessments = [assessment.to_dict() for assessment in build_novelty_summary(corpus_index)]

    summary: dict[str, object] = {
        "ticker": config.ticker,
        "benchmark": config.benchmark_ticker,
        "start": config.start,
        "end": config.end,
        "data_rows": int(len(price_frame)),
        "signal_name": strategy.name,
        "metrics": metrics,
        "statistical_tests": statistical_tests,
        "walk_forward": walk_forward_summary,
        "strategy_novelty": _strategy_payload(strategy),
        "registry": {
            "allowed": [spec.name for spec in DEFAULT_REGISTRY.allowed()],
            "rejected": [spec.name for spec in DEFAULT_REGISTRY.rejected()],
        },
        "benchmark_error": benchmark_error,
        "openbb_available": openbb_snapshot.available,
        "openbb_message": openbb_snapshot.message,
        "openbb_datasets": list(openbb_snapshot.datasets.keys()),
        "backtest_metadata": backtest_result.metadata,
        "benchmark_relative_attribution": benchmark_relative,
        "factor_model": factor_model,
        "factor_exposure": factor_model,
        "correlation_artifacts": {
            "csv": str(correlation_artifacts["csv"]),
            "json": str(correlation_artifacts["json"]),
            "markdown": str(correlation_artifacts["markdown"]),
            "png": str(correlation_artifacts["png"]),
            "summary": correlation_artifacts["summary"],
        },
        "corpus_index": _corpus_summary(corpus_index, corpus_artifacts),
        "candidate_strategies": {
            **_candidate_summary(candidate_set),
            "artifacts": _artifact_payload(candidate_artifacts),
        },
        "paper_novelty_assessments": novelty_assessments,
    }
    if benchmark_corr is not None:
        summary["benchmark_signal_correlation"] = benchmark_corr.round(6).to_dict()

    export_summary(
        output_dir,
        summary=summary,
        correlation=corr_matrix,
        trade_log=backtest_result.trades,
        feature_preview=feature_frame.head(5),
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--ticker", default="TSLA", help="Ticker symbol to research")
    parent.add_argument("--benchmark", default="SPY", help="Benchmark ticker")
    parent.add_argument("--output-dir", default="./outputs/tsla_run", help="Output directory")
    parent.add_argument("--start", default=None, help="Optional start date YYYY-MM-DD")
    parent.add_argument("--end", default=None, help="Optional end date YYYY-MM-DD")
    parent.add_argument("--cost-bps", type=float, default=5.0, help="Commission/cost in basis points")
    parent.add_argument("--slippage-bps", type=float, default=5.0, help="Slippage in basis points")
    parent.add_argument(
        "--corpus-root",
        default=str(CORPUS_ROOT),
        help="Location of the markdown paper corpus and ideation notes",
    )
    parent.add_argument(
        "--factor-csv",
        default=None,
        help="Optional local CSV of factor series for econometric attribution",
    )
    parent.add_argument(
        "--factor-date-column",
        default="date",
        help="Date column in the factor CSV (if provided)",
    )
    parent.add_argument(
        "--factor-columns",
        default=None,
        help="Optional comma-separated factor columns to load from the factor source; defaults to all columns",
    )
    parser = argparse.ArgumentParser(description="Run the TSLA research/backtest scaffold", parents=[parent])
    subparsers = parser.add_subparsers(dest="command")

    build_corpus = subparsers.add_parser("build-corpus", parents=[parent], help="Build the machine-readable paper corpus index")
    build_corpus.set_defaults(command="build-corpus")

    generate_candidates = subparsers.add_parser(
        "generate-candidates",
        parents=[parent],
        help="Generate candidate strategies from the paper corpus and ideation notes",
    )
    generate_candidates.set_defaults(command="generate-candidates")

    run_parser = subparsers.add_parser("run", parents=[parent], help="Run the baseline TSLA research pipeline")
    run_parser.set_defaults(command="run")
    return parser


def _run_build_corpus(args: argparse.Namespace) -> int:
    index = build_corpus_index(args.corpus_root)
    artifacts = save_corpus_artifacts(args.output_dir, index)
    print(f"Built corpus index with {len(index.entries)} papers -> {args.output_dir}")
    print(f"Corpus JSON: {artifacts['json']}")
    print(f"Corpus MD: {artifacts['markdown']}")
    return 0


def _run_generate_candidates(args: argparse.Namespace) -> int:
    index = build_corpus_index(args.corpus_root)
    candidates = generate_candidate_strategies(args.corpus_root)
    artifacts = save_candidate_artifacts(args.output_dir, candidates, corpus_index=index)
    print(f"Generated {len(candidates.allowed)} allowed and {len(candidates.rejected)} rejected candidates")
    print(f"Candidate JSON: {artifacts['json']}")
    print(f"Candidate MD: {artifacts['markdown']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    command = args.command or "run"

    if command == "build-corpus":
        return _run_build_corpus(args)
    if command == "generate-candidates":
        return _run_generate_candidates(args)

    config = PipelineConfig.from_args(
        ticker=args.ticker,
        output_dir=args.output_dir,
        start=args.start,
        end=args.end,
        benchmark_ticker=args.benchmark,
        cost_bps=args.cost_bps,
        slippage_bps=args.slippage_bps,
    )
    factor_provider = None
    factor_columns = [column.strip() for column in args.factor_columns.split(",") if column.strip()] if args.factor_columns else []
    if args.factor_csv:
        from tsla_research.data.factor_data import LocalCSVFactorDataProvider

        factor_provider = LocalCSVFactorDataProvider(args.factor_csv, date_column=args.factor_date_column)
    if factor_columns:
        config.metadata["factor_columns"] = factor_columns

    try:
        summary = run_pipeline(config, corpus_root=args.corpus_root, factor_provider=factor_provider)
    except YFinanceError as exc:
        parser.error(str(exc))
        return 2

    metrics = cast(dict[str, object], summary.get("metrics", {}))
    print(f"Completed research run for {config.ticker} -> {config.output_dir}")
    print(f"Summary JSON: {config.output_dir / 'report' / 'summary.json'}")
    print(f"Summary MD: {config.output_dir / 'report' / 'summary.md'}")
    print(f"CAGR: {metrics.get('cagr')}")
    print(f"Sharpe: {metrics.get('sharpe')}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
