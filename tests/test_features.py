from __future__ import annotations

from tsla_research.features.labels import build_forward_returns
from tsla_research.features.signals import build_feature_frame, generate_candidate_signals


def test_feature_and_label_generation(synthetic_ohlcv) -> None:
    features = build_feature_frame(synthetic_ohlcv)
    signals = generate_candidate_signals(features)
    labels = build_forward_returns(synthetic_ohlcv["close"], horizons=(1, 5, 20))

    assert "baseline_signal" in features.columns
    assert "momentum_trend" in signals.columns
    assert set(labels.columns) == {
        "fwd_return_1",
        "direction_1",
        "fwd_return_5",
        "direction_5",
        "fwd_return_20",
        "direction_20",
    }
    assert signals["baseline_signal"].dropna().isin([-1.0, 0.0, 1.0]).all()
    assert features.index.equals(synthetic_ohlcv.index)
    assert labels.index.equals(synthetic_ohlcv.index)
