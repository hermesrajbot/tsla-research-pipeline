from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tsla_research.cli import run_pipeline
from tsla_research.config import PipelineConfig
from tsla_research.data.openbb_loader import OpenBBSnapshot
from tsla_research.reports.export import export_summary


def _benchmark_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    close = pd.Series(range(len(index)), index=index, dtype=float) + 400.0
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": 1_000_000.0,
        },
        index=index,
    )


def test_export_summary_writes_artifacts(tmp_path: Path, synthetic_ohlcv) -> None:
    summary = {
        "ticker": "TSLA",
        "benchmark": "SPY",
        "metrics": {"cagr": 0.1, "sharpe": 1.2},
        "strategy_novelty": {"novelty_tag": "niche"},
    }
    artifacts = export_summary(tmp_path, summary=summary)
    assert artifacts["json"].exists()
    assert artifacts["markdown"].exists()
    data = json.loads(artifacts["json"].read_text())
    assert data["ticker"] == "TSLA"


def test_pipeline_runs_with_synthetic_loaders(tmp_path: Path, synthetic_ohlcv) -> None:
    benchmark = _benchmark_frame(synthetic_ohlcv.index)

    def price_loader(ticker: str, start: str | None, end: str | None) -> pd.DataFrame:
        assert ticker == "TSLA"
        return synthetic_ohlcv

    def benchmark_loader(ticker: str, start: str | None, end: str | None) -> pd.DataFrame:
        assert ticker == "SPY"
        return benchmark

    def openbb_loader(ticker: str) -> OpenBBSnapshot:
        return OpenBBSnapshot(ticker=ticker, available=False, message="not installed")

    config = PipelineConfig.from_args(ticker="TSLA", output_dir=tmp_path)
    summary = run_pipeline(
        config,
        price_loader=price_loader,
        benchmark_loader=benchmark_loader,
        openbb_loader=openbb_loader,
    )

    assert summary["ticker"] == "TSLA"
    assert summary["metrics"]["ending_equity"] > 0
    assert "walk_forward" in summary
    assert "statistical_tests" in summary
    assert "benchmark_relative_attribution" in summary
    assert "factor_exposure" in summary
    assert "correlation_artifacts" in summary
    artifacts = summary["correlation_artifacts"]
    assert Path(artifacts["csv"]).exists()
    assert Path(artifacts["json"]).exists()
    assert Path(artifacts["markdown"]).exists()
    assert (tmp_path / "report" / "summary.json").exists()
    assert (tmp_path / "report" / "summary.md").exists()
    assert (tmp_path / "data" / "ohlcv.csv").exists()
    assert (tmp_path / "backtest" / "equity_curve.csv").exists()
