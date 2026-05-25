from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from tsla_research.backtest.engine import BacktestResult


def annualized_cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    equity = equity.dropna()
    if equity.empty:
        return float("nan")
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    periods = max(len(equity) - 1, 1)
    years = periods / periods_per_year
    if start <= 0 or years <= 0:
        return float("nan")
    return (end / start) ** (1.0 / years) - 1.0


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    std = returns.std(ddof=0)
    if std == 0 or np.isnan(std):
        return float("nan")
    return (returns.mean() / std) * math.sqrt(periods_per_year)


def sortino_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    downside = returns.where(returns < 0.0, 0.0)
    downside_std = downside.std(ddof=0)
    if downside_std == 0 or np.isnan(downside_std):
        return float("nan")
    return (returns.mean() / downside_std) * math.sqrt(periods_per_year)


def max_drawdown(equity: pd.Series) -> float:
    equity = equity.dropna()
    if equity.empty:
        return float("nan")
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def win_rate(returns: pd.Series) -> float:
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    return float((returns > 0).mean())


def average_turnover(turnover: pd.Series) -> float:
    turnover = turnover.dropna()
    if turnover.empty:
        return float("nan")
    return float(turnover.mean())


def evaluate_backtest(result: BacktestResult) -> dict[str, float]:
    curve = result.equity_curve
    metrics = {
        "cagr": annualized_cagr(curve["equity"]),
        "sharpe": sharpe_ratio(curve["strategy_return"]),
        "sortino": sortino_ratio(curve["strategy_return"]),
        "max_drawdown": max_drawdown(curve["equity"]),
        "win_rate": win_rate(curve["strategy_return"]),
        "turnover": average_turnover(curve["turnover"]),
        "ending_equity": float(curve["equity"].iloc[-1]) if not curve.empty else float("nan"),
        "total_return": float(curve["equity"].iloc[-1] / curve["equity"].iloc[0] - 1.0) if len(curve) > 1 else float("nan"),
    }
    return metrics


def safe_round_metrics(metrics: dict[str, Any], digits: int = 6) -> dict[str, Any]:
    rounded: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, float) and not np.isnan(value):
            rounded[key] = round(value, digits)
        else:
            rounded[key] = value
    return rounded
