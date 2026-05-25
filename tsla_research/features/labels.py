from __future__ import annotations

from typing import Iterable

import pandas as pd


def build_forward_returns(close: pd.Series, horizons: Iterable[int] = (1, 5, 20)) -> pd.DataFrame:
    """Build forward return labels for the given horizons."""

    if close.empty:
        raise ValueError("Close series is empty")

    labels = pd.DataFrame(index=close.index)
    close = close.astype(float)
    for horizon in horizons:
        if horizon <= 0:
            raise ValueError("Horizons must be positive integers")
        labels[f"fwd_return_{horizon}"] = close.shift(-horizon) / close - 1.0
        labels[f"direction_{horizon}"] = labels[f"fwd_return_{horizon}"].apply(
            lambda value: 1 if value > 0 else (-1 if value < 0 else 0)
        )
    return labels
