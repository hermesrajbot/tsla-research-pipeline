from __future__ import annotations

from tsla_research.backtest.engine import run_backtest
from tsla_research.eval.exposures import trade_summary
from tsla_research.eval.stat_tests import bootstrap_confidence_interval, evaluate_statistical_tests


def test_backtest_trade_log_includes_attribution_fields(synthetic_ohlcv) -> None:
    signal = synthetic_ohlcv["close"].copy()
    signal[:] = 1.0
    signal.iloc[20:40] = 0.0
    signal.iloc[40:60] = -1.0
    signal.iloc[60:] = 0.0

    result = run_backtest(synthetic_ohlcv, signal, cost_bps=0.0, slippage_bps=0.0)
    trades = result.trades

    expected_columns = {
        "trade_id",
        "entry_date",
        "exit_date",
        "direction",
        "entry_position",
        "exit_position",
        "holding_period_days",
        "gross_return",
        "net_return",
        "gross_pnl",
        "net_pnl",
    }

    assert expected_columns.issubset(set(trades.columns))
    assert not trades.empty
    assert trades["holding_period_days"].min() >= 1


def test_trade_summary_and_statistical_tests_are_reported(synthetic_ohlcv) -> None:
    signal = synthetic_ohlcv["close"].copy()
    signal[:] = 1.0
    signal.iloc[20:40] = 0.0
    signal.iloc[40:60] = -1.0
    signal.iloc[60:] = 0.0

    result = run_backtest(synthetic_ohlcv, signal, cost_bps=0.0, slippage_bps=0.0)
    summary = trade_summary(result.trades)
    stats = evaluate_statistical_tests(result, bootstrap_samples=500, seed=7)

    ci = bootstrap_confidence_interval(result.returns, bootstrap_samples=250, seed=7)

    assert summary["trade_count"] >= 1
    assert summary["average_holding_period"] >= 1
    assert summary["payoff_ratio"] >= 0
    assert summary["win_rate"] >= 0
    assert ci["lower"] <= ci["estimate"] <= ci["upper"]
    assert "daily_return_t_stat" in stats
    assert "calmar_ratio" in stats
    assert "trade_payoff_ratio" in stats
    assert stats["average_holding_period"] >= 1
