from __future__ import annotations

import pandas as pd

from tsla_research.backtest.engine import run_backtest
from tsla_research.eval.metrics import evaluate_backtest


def test_backtest_supports_long_and_short(synthetic_ohlcv) -> None:
    signal = pd.Series(1.0, index=synthetic_ohlcv.index)
    result_long = run_backtest(synthetic_ohlcv, signal, cost_bps=0.0, slippage_bps=0.0)
    metrics_long = evaluate_backtest(result_long)

    short_signal = pd.Series(-1.0, index=synthetic_ohlcv.index)
    result_short = run_backtest(synthetic_ohlcv, short_signal, cost_bps=0.0, slippage_bps=0.0)
    metrics_short = evaluate_backtest(result_short)

    assert result_long.equity_curve["position"].iloc[1] == 1.0
    assert result_short.equity_curve["position"].iloc[1] == -1.0
    assert metrics_long["ending_equity"] > 1.0
    assert metrics_short["ending_equity"] < 1.0
    assert metrics_long["turnover"] >= 0.0
    assert not result_long.trades.empty
