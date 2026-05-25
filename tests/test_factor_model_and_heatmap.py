from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsla_research.data.factor_data import FactorDataProvider, LocalCSVFactorDataProvider, NullFactorDataProvider
from tsla_research.eval.correlation import export_correlation_artifacts
from tsla_research.eval.factor_model import fit_factor_model


def test_export_correlation_artifacts_writes_png_heatmap(tmp_path: Path) -> None:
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
    assert artifacts["png"].exists()
    assert artifacts["png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert artifacts["summary"]["heatmap_png"] == str(artifacts["png"])


def test_fit_factor_model_returns_econometric_statistics() -> None:
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    value = np.linspace(-1.5, 1.5, len(dates))
    momentum = np.sin(np.linspace(0.0, 3.0 * np.pi, len(dates)))
    quality = np.cos(np.linspace(0.0, 2.0 * np.pi, len(dates)))
    noise = np.linspace(-0.01, 0.01, len(dates))
    target = 0.25 + 1.8 * value - 0.75 * momentum + 0.5 * quality + noise

    frame = pd.DataFrame(
        {
            "strategy_return": target,
            "value": value,
            "momentum": momentum,
            "quality": quality,
        },
        index=dates,
    )

    summary = fit_factor_model(frame, target_col="strategy_return", factor_cols=["value", "momentum", "quality"])

    assert summary["n_obs"] == len(dates)
    assert summary["target_col"] == "strategy_return"
    assert summary["factor_cols"] == ["value", "momentum", "quality"]
    assert summary["coefficients"]["value"] == pytest.approx(1.8, abs=0.05)
    assert summary["coefficients"]["momentum"] == pytest.approx(-0.75, abs=0.05)
    assert summary["coefficients"]["quality"] == pytest.approx(0.5, abs=0.05)
    assert summary["adj_r2"] >= summary["r2"] - 1e-12
    assert summary["t_stats"]["value"] != 0.0
    assert 0.0 <= summary["p_values"]["value"] <= 1.0
    assert summary["importance_ranking"][0] == "value"
    assert "largest absolute standardized exposure" in str(summary["interpretation"]).lower()
    assert summary["residual_std"] >= 0.0


def test_factor_data_provider_interface_supports_local_and_null_sources(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    factor_csv = tmp_path / "factors.csv"
    pd.DataFrame(
        {
            "date": dates,
            "value": np.arange(5, dtype=float),
            "momentum": np.arange(10, 15, dtype=float),
        }
    ).to_csv(factor_csv, index=False)

    provider = LocalCSVFactorDataProvider(factor_csv, date_column="date")
    frame = provider.fetch(["value", "momentum"], start="2024-01-02", end="2024-01-06")

    assert list(frame.columns) == ["value", "momentum"]
    assert frame.index.min() == pd.Timestamp("2024-01-02")
    assert frame.index.max() == pd.Timestamp("2024-01-05")
    assert isinstance(provider, FactorDataProvider)

    null_provider = NullFactorDataProvider()
    empty = null_provider.fetch(["value"], start="2024-01-01", end="2024-01-31")
    assert empty.empty
    assert list(empty.columns) == ["value"]
    assert empty.attrs.get("provider") == "null"
