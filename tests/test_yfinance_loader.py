from __future__ import annotations

import pandas as pd

from tsla_research.data.yfinance_loader import _normalize_yfinance_frame


def test_yfinance_normalization_handles_standard_columns() -> None:
    frame = pd.DataFrame(
        {
            "Open": [1.0, 2.0],
            "High": [1.5, 2.5],
            "Low": [0.8, 1.8],
            "Close": [1.2, 2.2],
            "Adj Close": [1.2, 2.2],
            "Volume": [100.0, 200.0],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    normalized = _normalize_yfinance_frame(frame, "TSLA")
    assert list(normalized.columns) == ["open", "high", "low", "close", "adj_close", "volume"]
    assert normalized.index.name == "date"
    assert normalized.iloc[0]["close"] == 1.2
