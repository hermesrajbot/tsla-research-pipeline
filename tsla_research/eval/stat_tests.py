from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

from tsla_research.backtest.engine import BacktestResult
from tsla_research.eval.exposures import trade_summary
from tsla_research.eval.metrics import annualized_cagr, max_drawdown


def bootstrap_confidence_interval(
    values: pd.Series | np.ndarray | list[float],
    *,
    bootstrap_samples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"estimate": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0.0}

    rng = np.random.default_rng(seed)
    stats = np.empty(bootstrap_samples, dtype=float)
    for i in range(bootstrap_samples):
        sample = rng.choice(arr, size=arr.size, replace=True)
        stats[i] = float(statistic(sample))

    alpha = 1.0 - confidence_level
    estimate = float(statistic(arr))
    lower = float(np.quantile(stats, alpha / 2.0))
    upper = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return {"estimate": estimate, "lower": lower, "upper": upper, "n": float(arr.size)}


def one_sample_t_test(values: pd.Series | np.ndarray | list[float], population_mean: float = 0.0) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = arr.size
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "t_stat": float("nan"), "p_value": float("nan"), "n": 0.0}

    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else float("nan")
    if not np.isfinite(std) or std == 0.0:
        t_stat = float("nan")
        p_value = float("nan")
    else:
        t_stat = (mean - population_mean) / (std / math.sqrt(n))
        # Normal approximation keeps this dependency-free and is sufficient for
        # the offline research scaffold.
        p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t_stat) / math.sqrt(2.0))))
    return {"mean": mean, "std": std, "t_stat": float(t_stat), "p_value": float(p_value), "n": float(n)}


def evaluate_statistical_tests(
    result: BacktestResult,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    curve = result.equity_curve
    daily_returns = curve["strategy_return"] if "strategy_return" in curve.columns else pd.Series(dtype=float)
    trades = result.trades

    daily_t_test = one_sample_t_test(daily_returns)
    daily_ci = bootstrap_confidence_interval(
        daily_returns,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    trade_stats = trade_summary(trades)

    cagr = annualized_cagr(curve["equity"])
    mdd = max_drawdown(curve["equity"])
    calmar = float(cagr / abs(mdd)) if np.isfinite(cagr) and np.isfinite(mdd) and mdd < 0 else float("nan")

    return {
        "daily_return_mean": daily_t_test["mean"],
        "daily_return_std": daily_t_test["std"],
        "daily_return_t_stat": daily_t_test["t_stat"],
        "daily_return_p_value": daily_t_test["p_value"],
        "daily_return_bootstrap_mean": daily_ci["estimate"],
        "daily_return_bootstrap_lower": daily_ci["lower"],
        "daily_return_bootstrap_upper": daily_ci["upper"],
        "trade_count": trade_stats["trade_count"],
        "trade_win_rate": trade_stats["win_rate"],
        "trade_payoff_ratio": trade_stats["payoff_ratio"],
        "average_holding_period": trade_stats["average_holding_period"],
        "average_net_return": trade_stats["average_net_return"],
        "turnover": float(curve["turnover"].mean()) if "turnover" in curve.columns and not curve.empty else float("nan"),
        "max_drawdown": mdd,
        "calmar_ratio": calmar,
    }
