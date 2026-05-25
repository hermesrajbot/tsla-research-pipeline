from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from tsla_research.backtest.engine import run_backtest
from tsla_research.eval.metrics import evaluate_backtest


def _as_index_position(index: pd.Index, position: int) -> Any:
    return index[position]


@dataclass(slots=True)
class WalkForwardSplit:
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_start_label: Any
    train_end_label: Any
    test_start_label: Any
    test_end_label: Any

    @property
    def train_len(self) -> int:
        return self.train_end - self.train_start

    @property
    def test_len(self) -> int:
        return self.test_end - self.test_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "train_start_label": self.train_start_label,
            "train_end_label": self.train_end_label,
            "test_start_label": self.test_start_label,
            "test_end_label": self.test_end_label,
            "train_len": self.train_len,
            "test_len": self.test_len,
        }


def generate_walk_forward_splits(
    index: pd.Index,
    *,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    gap: int = 0,
) -> list[WalkForwardSplit]:
    if train_size <= 0:
        raise ValueError("train_size must be positive")
    if test_size <= 0:
        raise ValueError("test_size must be positive")
    if gap < 0:
        raise ValueError("gap must be non-negative")

    step = test_size if step_size is None else step_size
    if step <= 0:
        raise ValueError("step_size must be positive")

    splits: list[WalkForwardSplit] = []
    start = 0
    n = len(index)
    while start + train_size + gap + test_size <= n:
        train_start = start
        train_end = start + train_size
        test_start = train_end + gap
        test_end = test_start + test_size
        splits.append(
            WalkForwardSplit(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_start_label=_as_index_position(index, train_start),
                train_end_label=_as_index_position(index, train_end - 1),
                test_start_label=_as_index_position(index, test_start),
                test_end_label=_as_index_position(index, test_end - 1),
            )
        )
        start += step
    return splits


def _aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    if not fold_metrics:
        return {"fold_count": 0.0}

    numeric_keys = {
        key
        for metrics in fold_metrics
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    }
    aggregate: dict[str, float] = {"fold_count": float(len(fold_metrics))}
    for key in sorted(numeric_keys):
        values = [float(metrics[key]) for metrics in fold_metrics if key in metrics and pd.notna(metrics[key])]
        aggregate[f"mean_{key}"] = float(sum(values) / len(values)) if values else float("nan")
    return aggregate


def run_walk_forward_validation(
    price_frame: pd.DataFrame,
    signal: pd.Series,
    *,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    gap: int = 0,
    cost_bps: float = 5.0,
    slippage_bps: float = 5.0,
    initial_capital: float = 1.0,
    allow_short: bool = True,
) -> dict[str, Any]:
    splits = generate_walk_forward_splits(
        price_frame.index,
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        gap=gap,
    )

    folds: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, float]] = []

    for split in splits:
        test_prices = price_frame.iloc[split.test_start : split.test_end].copy()
        test_signal = signal.reindex(test_prices.index)
        result = run_backtest(
            test_prices,
            test_signal,
            cost_bps=cost_bps,
            slippage_bps=slippage_bps,
            initial_capital=initial_capital,
            allow_short=allow_short,
        )
        metrics = evaluate_backtest(result)
        fold_metrics.append(metrics)
        folds.append(
            {
                **split.to_dict(),
                "metrics": metrics,
                "ending_equity": metrics.get("ending_equity", float("nan")),
                "total_return": metrics.get("total_return", float("nan")),
            }
        )

    return {
        "fold_count": len(folds),
        "folds": folds,
        "aggregate_metrics": _aggregate_fold_metrics(fold_metrics),
    }
