from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


REQUIRED_OHLCV_COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")


@dataclass(slots=True)
class DataLoadResult:
    provider: str
    ticker: str
    frame: pd.DataFrame
    metadata: dict[str, Any]


class YFinanceError(RuntimeError):
    """Raised when yfinance data cannot be loaded."""


def _normalize_yfinance_frame(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if frame.empty:
        raise YFinanceError(f"No data returned for ticker {ticker}")

    data = frame.copy()

    # yfinance may return multi-index columns for multiple tickers.
    if isinstance(data.columns, pd.MultiIndex):
        if ticker in data.columns.get_level_values(-1):
            data = data.xs(ticker, axis=1, level=-1).copy()
        elif ticker in data.columns.get_level_values(0):
            data = data[ticker].copy()
        else:
            data.columns = ["_".join(str(part) for part in col if part) for col in data.columns]

    column_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    data = data.rename(columns=column_map)

    for column in REQUIRED_OHLCV_COLUMNS:
        if column not in data.columns:
            if column == "adj_close" and "close" in data.columns:
                data[column] = data["close"]
            elif column == "volume":
                data[column] = 0.0
            else:
                raise YFinanceError(f"Missing required column '{column}' for {ticker}")

    data = data.loc[:, list(REQUIRED_OHLCV_COLUMNS)]
    data = data.dropna(how="all")
    data.index = pd.to_datetime(data.index).tz_localize(None)
    data.index.name = "date"
    numeric_columns = [col for col in data.columns if col != "volume"]
    data[numeric_columns] = data[numeric_columns].astype(float)
    data["volume"] = data["volume"].fillna(0).astype(float)
    return data.sort_index()


def download_daily_ohlcv(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    auto_adjust: bool = False,
) -> pd.DataFrame:
    """Download daily OHLCV history from yfinance."""

    try:
        import yfinance as yf
    except Exception as exc:  # pragma: no cover - import guarded in tests
        raise YFinanceError("yfinance is not installed") from exc

    frame = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=auto_adjust,
        actions=True,
        progress=False,
        group_by="column",
        threads=False,
    )
    return _normalize_yfinance_frame(frame, ticker)


def download_benchmark_ohlcv(
    ticker: str = "SPY",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    return download_daily_ohlcv(ticker=ticker, start=start, end=end)
