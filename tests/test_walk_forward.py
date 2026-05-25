from __future__ import annotations

import pandas as pd

from tsla_research.backtest.walk_forward import generate_walk_forward_splits, run_walk_forward_validation


def test_walk_forward_split_boundaries_have_no_leakage(synthetic_ohlcv) -> None:
    splits = generate_walk_forward_splits(
        synthetic_ohlcv.index,
        train_size=40,
        test_size=10,
        step_size=10,
        gap=2,
    )

    assert len(splits) >= 1
    first = splits[0]
    assert first.train_end < first.test_start
    assert first.test_start - first.train_end == 2
    assert first.train_len == 40
    assert first.test_len == 10
    assert first.train_start_label == synthetic_ohlcv.index[0]
    assert first.test_start_label == synthetic_ohlcv.index[42]


def test_walk_forward_validation_returns_fold_summary(synthetic_ohlcv) -> None:
    signal = pd.Series(1.0, index=synthetic_ohlcv.index)

    summary = run_walk_forward_validation(
        synthetic_ohlcv,
        signal,
        train_size=40,
        test_size=10,
        step_size=10,
        gap=2,
        cost_bps=0.0,
        slippage_bps=0.0,
    )

    assert summary["fold_count"] >= 1
    assert len(summary["folds"]) == summary["fold_count"]
    assert all(fold["test_end"] > fold["test_start"] for fold in summary["folds"])
    assert "mean_ending_equity" in summary["aggregate_metrics"]
    assert summary["aggregate_metrics"]["mean_ending_equity"] > 0
