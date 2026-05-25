from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "daily_return",
    "log_return",
    "gap_return",
    "momentum_5",
    "momentum_10",
    "momentum_20",
    "momentum_60",
    "volatility_10",
    "volatility_20",
    "volume_zscore_20",
    "range_pct",
    "trend_spread_20_60",
    "mean_reversion_5",
    "baseline_signal",
]


@dataclass(slots=True)
class SignalBundle:
    features: pd.DataFrame
    signals: pd.DataFrame


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def build_feature_frame(price_frame: pd.DataFrame) -> pd.DataFrame:
    """Build a feature matrix from daily OHLCV data.

    All features are trailing-window calculations. The backtest engine applies
    the signal with a one-day lag to avoid look-ahead bias.
    """

    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(price_frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame = price_frame.copy().sort_index()
    close = frame["close"].astype(float)
    open_ = frame["open"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    volume = frame["volume"].astype(float)

    features = pd.DataFrame(index=frame.index)
    features["daily_return"] = close.pct_change()
    features["log_return"] = np.log(close / close.shift(1))
    features["gap_return"] = open_ / close.shift(1) - 1.0
    features["momentum_5"] = close.pct_change(5)
    features["momentum_10"] = close.pct_change(10)
    features["momentum_20"] = close.pct_change(20)
    features["momentum_60"] = close.pct_change(60)
    features["volatility_10"] = features["daily_return"].rolling(10, min_periods=10).std(ddof=0)
    features["volatility_20"] = features["daily_return"].rolling(20, min_periods=20).std(ddof=0)
    features["volume_zscore_20"] = _rolling_zscore(volume, 20)
    features["range_pct"] = (high - low) / close.replace(0.0, np.nan)
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    features["trend_spread_20_60"] = ma20 / ma60 - 1.0
    features["mean_reversion_5"] = -close.pct_change(5)

    baseline = (
        0.7 * features["momentum_20"].fillna(0.0)
        + 0.3 * features["trend_spread_20_60"].fillna(0.0)
        - 0.1 * features["volatility_20"].fillna(0.0)
    )
    features["baseline_signal"] = np.sign(baseline).astype(float)
    features["baseline_signal"] = features["baseline_signal"].replace(0.0, 0.0)

    return features


def generate_candidate_signals(features: pd.DataFrame) -> pd.DataFrame:
    """Create a compact panel of candidate signals for analysis."""

    required = {"momentum_5", "momentum_20", "mean_reversion_5", "trend_spread_20_60", "volume_zscore_20"}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

    signals = pd.DataFrame(index=features.index)
    signals["momentum_trend"] = np.sign(features["momentum_20"] + 0.5 * features["trend_spread_20_60"])
    signals["mean_reversion"] = np.sign(features["mean_reversion_5"])
    signals["volatility_breakout"] = np.sign(features["momentum_5"] - features["volatility_20"].fillna(0.0))
    signals["volume_confirmation"] = np.sign(features["momentum_20"] * features["volume_zscore_20"].fillna(0.0))
    signals["baseline_signal"] = features["baseline_signal"]
    signals = signals.fillna(0.0).clip(-1.0, 1.0)
    return signals


def build_signal_bundle(price_frame: pd.DataFrame) -> SignalBundle:
    features = build_feature_frame(price_frame)
    signals = generate_candidate_signals(features)
    return SignalBundle(features=features, signals=signals)
