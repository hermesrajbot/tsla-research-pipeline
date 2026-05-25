from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metadata: dict[str, float | int | str]

    @property
    def returns(self) -> pd.Series:
        return self.equity_curve["strategy_return"]


def _normalize_signal(signal: pd.Series, allow_short: bool) -> pd.Series:
    position = signal.copy().astype(float).fillna(0.0)
    position = position.clip(-1.0, 1.0)
    if not allow_short:
        position = position.clip(0.0, 1.0)
    return position.round().astype(float)


def _build_trade_log(
    position: pd.Series,
    asset_returns: pd.Series,
    strategy_return: pd.Series,
    equity_curve: pd.Series,
    costs: pd.Series,
) -> pd.DataFrame:
    runs = position.ne(position.shift()).cumsum()
    rows: list[dict[str, object]] = []
    trade_id = 0

    for _, segment in position.groupby(runs):
        current_position = float(segment.iloc[0])
        if current_position == 0.0:
            continue

        idx = segment.index
        start = idx[0]
        end = idx[-1]
        prev_idx = equity_curve.index.get_loc(start)
        entry_equity = float(equity_curve.iloc[prev_idx - 1]) if prev_idx > 0 else float(equity_curve.iloc[0] / (1.0 + strategy_return.iloc[0]) if strategy_return.iloc[0] != -1.0 else equity_curve.iloc[0])
        exit_equity = float(equity_curve.loc[end])
        gross_return = float((1.0 + asset_returns.loc[idx]).prod() - 1.0)
        net_return = float((1.0 + strategy_return.loc[idx]).prod() - 1.0)
        gross_pnl = float(entry_equity * gross_return)
        net_pnl = float(exit_equity - entry_equity)

        rows.append(
            {
                "trade_id": trade_id,
                "date": start,
                "from_position": float(position.shift().loc[start]) if position.index.get_loc(start) > 0 else 0.0,
                "to_position": current_position,
                "turnover": abs(current_position - (float(position.shift().loc[start]) if position.index.get_loc(start) > 0 else 0.0)),
                "cost": float(costs.loc[start]),
                "asset_return": float(asset_returns.loc[start]),
                "entry_date": start,
                "exit_date": end,
                "direction": 1.0 if current_position > 0 else -1.0,
                "entry_position": current_position,
                "exit_position": current_position,
                "holding_period_days": int(len(idx)),
                "gross_return": gross_return,
                "net_return": net_return,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "entry_equity": entry_equity,
                "exit_equity": exit_equity,
            }
        )
        trade_id += 1

    return pd.DataFrame(rows)


def run_backtest(
    price_frame: pd.DataFrame,
    signal: pd.Series,
    *,
    cost_bps: float = 5.0,
    slippage_bps: float = 5.0,
    initial_capital: float = 1.0,
    allow_short: bool = True,
) -> BacktestResult:
    """Run a daily vectorized backtest.

    The signal is interpreted as the desired target position on day *t* and is
    applied with a one-day lag so that today's decision affects tomorrow's
    close-to-close return, avoiding look-ahead bias.
    """

    if "close" not in price_frame.columns:
        raise ValueError("price_frame must include a 'close' column")
    if signal.empty:
        raise ValueError("signal is empty")

    close = price_frame["close"].astype(float)
    asset_returns = close.pct_change().fillna(0.0)
    target_position = _normalize_signal(signal.reindex(close.index), allow_short=allow_short)
    position = target_position.shift(1).fillna(0.0)

    turnover = position.diff().abs().fillna(position.abs())
    cost_rate = (cost_bps + slippage_bps) / 10_000.0
    costs = turnover * cost_rate
    gross_return = position * asset_returns
    strategy_return = gross_return - costs

    equity = initial_capital * (1.0 + strategy_return).cumprod()
    equity_curve = pd.DataFrame(
        {
            "asset_return": asset_returns,
            "target_position": target_position,
            "position": position,
            "turnover": turnover,
            "cost": costs,
            "gross_return": gross_return,
            "strategy_return": strategy_return,
            "equity": equity,
        },
        index=close.index,
    )

    trades = _build_trade_log(position, asset_returns, strategy_return, equity, costs)

    metadata = {
        "cost_bps": cost_bps,
        "slippage_bps": slippage_bps,
        "initial_capital": initial_capital,
        "allow_short": int(allow_short),
        "days": int(len(equity_curve)),
    }
    return BacktestResult(equity_curve=equity_curve, trades=trades, metadata=metadata)
