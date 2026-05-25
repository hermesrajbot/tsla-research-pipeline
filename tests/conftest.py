from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def synthetic_ohlcv() -> pd.DataFrame:
    dates = pd.date_range("2022-01-03", periods=120, freq="B")
    trend = np.linspace(100.0, 145.0, len(dates))
    seasonal = 2.5 * np.sin(np.linspace(0.0, 10.0, len(dates)))
    close = trend + seasonal
    open_ = close * (1.0 + 0.001 * np.cos(np.linspace(0.0, 8.0, len(dates))))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = np.linspace(1_000_000, 1_500_000, len(dates))
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": volume,
        },
        index=dates,
    )
