from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsla_research.eval.correlation import export_correlation_artifacts
from tsla_research.eval.exposures import benchmark_relative_attribution, factor_exposure_summary


def test_factor_exposure_summary_recovers_linear_beta() -> None:
    dates = pd.date_range("2024-01-01", periods=12, freq="B")
    factor = pd.Series(np.linspace(-1.0, 1.0, len(dates)), index=dates, name="momentum")
    noise = pd.Series(np.zeros(len(dates)), index=dates)
    target = 0.5 + 2.0 * factor + noise
    frame = pd.DataFrame({"strategy_return": target, "momentum": factor})

    summary = factor_exposure_summary(frame, target_col="strategy_return", factor_cols=["momentum"])

    assert summary["n_obs"] == len(dates)
    assert summary["coefficients"]["momentum"] == pytest.approx(2.0, abs=1e-6)
    assert summary["intercept"] == pytest.approx(0.5, abs=1e-6)
    assert summary["r2"] == pytest.approx(1.0, abs=1e-6)


def test_benchmark_relative_attribution_uses_aligned_returns() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    strategy_returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.01], index=dates, name="strategy_return")
    benchmark_returns = pd.Series([0.00, 0.01, -0.005, 0.01, 0.00, 0.0], index=dates, name="benchmark_return")

    summary = benchmark_relative_attribution(strategy_returns, benchmark_returns)

    assert summary["aligned_observations"] == len(dates)
    assert summary["strategy_total_return"] == pytest.approx((1.01 * 1.02 * 0.99 * 1.03 * 1.0 * 1.01) - 1.0)
    assert summary["benchmark_total_return"] == pytest.approx((1.0 * 1.01 * 0.995 * 1.01 * 1.0 * 1.0) - 1.0)
    assert summary["active_total_return"] == pytest.approx(summary["strategy_total_return"] - summary["benchmark_total_return"])
    assert summary["tracking_error"] >= 0.0
    assert "information_ratio" in summary


def test_export_correlation_artifacts_writes_heatmap_ready_outputs(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "signal_a": [1.0, 2.0, 3.0, 4.0],
            "signal_b": [4.0, 3.0, 2.0, 1.0],
            "signal_c": [1.0, 1.0, 2.0, 2.0],
        }
    )

    artifacts = export_correlation_artifacts(tmp_path, frame, name="signals")

    assert artifacts["csv"].exists()
    assert artifacts["json"].exists()
    assert artifacts["markdown"].exists()
    assert artifacts["summary"]["matrix_shape"] == [3, 3]
    assert any("signal_a" in line for line in artifacts["summary"]["top_correlations_preview"])
