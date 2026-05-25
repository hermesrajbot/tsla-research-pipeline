from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tsla_research.eval.metrics import annualized_cagr


def trade_summary(trades: pd.DataFrame) -> dict[str, float]:
    """Summarize per-trade attribution fields.

    The input is expected to come from ``run_backtest`` and contain the
    per-trade fields generated from contiguous position runs.
    """

    if trades.empty:
        return {
            "trade_count": 0.0,
            "long_trades": 0.0,
            "short_trades": 0.0,
            "win_rate": float("nan"),
            "payoff_ratio": float("nan"),
            "average_holding_period": float("nan"),
            "average_net_return": float("nan"),
            "average_gross_return": float("nan"),
            "total_net_pnl": float("nan"),
            "total_gross_pnl": float("nan"),
        }

    df = trades.copy()
    if "net_return" not in df.columns and "trade_return" in df.columns:
        df["net_return"] = df["trade_return"]
    if "gross_return" not in df.columns:
        df["gross_return"] = df.get("net_return", pd.Series(index=df.index, dtype=float))

    wins = df["net_return"] > 0
    gains = df.loc[df["net_return"] > 0, "net_return"]
    losses = df.loc[df["net_return"] < 0, "net_return"].abs()

    payoff_ratio = float(gains.mean() / losses.mean()) if not gains.empty and not losses.empty and losses.mean() != 0 else float("nan")

    return {
        "trade_count": float(len(df)),
        "long_trades": float((df["direction"] > 0).sum()) if "direction" in df.columns else float("nan"),
        "short_trades": float((df["direction"] < 0).sum()) if "direction" in df.columns else float("nan"),
        "win_rate": float(wins.mean()),
        "payoff_ratio": payoff_ratio,
        "average_holding_period": float(df["holding_period_days"].mean()) if "holding_period_days" in df.columns else float("nan"),
        "average_net_return": float(df["net_return"].mean()),
        "average_gross_return": float(df["gross_return"].mean()),
        "total_net_pnl": float(df["net_pnl"].sum()) if "net_pnl" in df.columns else float("nan"),
        "total_gross_pnl": float(df["gross_pnl"].sum()) if "gross_pnl" in df.columns else float("nan"),
    }


def _safe_float(value: float) -> float:
    return float(value) if np.isfinite(value) else float("nan")


def factor_exposure_summary(
    frame: pd.DataFrame,
    *,
    target_col: str,
    factor_cols: list[str] | tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Estimate linear factor exposures with a simple OLS fit.

    The summary is intentionally dependency-light and works on any numeric
    columns. It returns raw coefficients, standardized coefficients, and a
    short interpretation to make report generation straightforward.
    """

    if target_col not in frame.columns:
        raise ValueError(f"target_col '{target_col}' is not present in the frame")

    if factor_cols is None:
        factor_cols = [col for col in frame.select_dtypes(include="number").columns if col != target_col]
    else:
        factor_cols = list(factor_cols)

    if not factor_cols:
        raise ValueError("At least one factor column is required")

    cols = [target_col, *factor_cols]
    aligned = frame.loc[:, cols].dropna()
    if aligned.empty:
        raise ValueError("No overlapping non-null rows available for factor exposure analysis")

    y = aligned[target_col].to_numpy(dtype=float)
    x = aligned[factor_cols].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(aligned)), x])
    coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
    predictions = design @ coeffs
    residuals = y - predictions

    target_std = float(aligned[target_col].std(ddof=0))
    factor_stds = aligned[factor_cols].std(ddof=0)
    standardized: dict[str, float] = {}
    correlations: dict[str, float] = {}
    coefficients: dict[str, float] = {}
    for idx, factor in enumerate(factor_cols, start=1):
        raw_coeff = float(coeffs[idx])
        coefficients[factor] = raw_coeff
        factor_values = aligned[factor]
        factor_std = float(factor_values.std(ddof=0))
        if target_std == 0.0 or factor_std == 0.0 or not np.isfinite(target_std) or not np.isfinite(factor_std):
            correlations[factor] = float("nan")
            standardized[factor] = float("nan")
        else:
            correlations[factor] = float(np.corrcoef(aligned[target_col].to_numpy(dtype=float), factor_values.to_numpy(dtype=float))[0, 1])
            standardized[factor] = raw_coeff * factor_std / target_std

    residual_std = float(np.std(residuals, ddof=0)) if len(residuals) else float("nan")
    ss_res = float(np.sum(np.square(residuals)))
    ss_tot = float(np.sum(np.square(y - y.mean())))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    ranked_factors = sorted(
        factor_cols,
        key=lambda factor: (0.0 if np.isnan(standardized[factor]) else abs(standardized[factor])),
        reverse=True,
    )
    dominant = ranked_factors[0] if ranked_factors else None
    dominant_direction = None
    if dominant is not None and np.isfinite(standardized[dominant]):
        dominant_direction = "positive" if standardized[dominant] >= 0 else "negative"

    if dominant is None:
        interpretation = "No dominant factor exposure identified."
    else:
        interpretation = (
            f"Largest standardized exposure is {dominant} ({dominant_direction}); "
            f"model fit explains {r2:.3f} of variance."
        )

    return {
        "target_col": target_col,
        "factor_cols": factor_cols,
        "n_obs": int(len(aligned)),
        "intercept": float(coeffs[0]),
        "coefficients": coefficients,
        "standardized_coefficients": standardized,
        "correlations": correlations,
        "r2": _safe_float(r2),
        "residual_std": _safe_float(residual_std),
        "dominant_factor": dominant,
        "interpretation": interpretation,
    }


def benchmark_relative_attribution(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Summarize benchmark-relative performance attribution."""

    if strategy_returns.name is None:
        strategy_returns = strategy_returns.rename("strategy_return")
    if benchmark_returns.name is None:
        benchmark_returns = benchmark_returns.rename("benchmark_return")

    aligned = pd.concat(
        [strategy_returns.astype(float), benchmark_returns.astype(float)],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("No overlapping observations for benchmark attribution")

    aligned.columns = ["strategy_return", "benchmark_return"]
    active_returns = aligned["strategy_return"] - aligned["benchmark_return"]

    strategy_equity = (1.0 + aligned["strategy_return"]).cumprod()
    benchmark_equity = (1.0 + aligned["benchmark_return"]).cumprod()

    strategy_total_return = float(strategy_equity.iloc[-1] - 1.0)
    benchmark_total_return = float(benchmark_equity.iloc[-1] - 1.0)
    active_total_return = float(strategy_total_return - benchmark_total_return)
    relative_wealth_return = float(strategy_equity.iloc[-1] / benchmark_equity.iloc[-1] - 1.0)

    strategy_cagr = annualized_cagr(strategy_equity, periods_per_year=periods_per_year)
    benchmark_cagr = annualized_cagr(benchmark_equity, periods_per_year=periods_per_year)
    excess_cagr = float(strategy_cagr - benchmark_cagr) if np.isfinite(strategy_cagr) and np.isfinite(benchmark_cagr) else float("nan")

    active_mean = float(active_returns.mean())
    active_std = float(active_returns.std(ddof=0))
    tracking_error = float(active_std * math.sqrt(periods_per_year)) if np.isfinite(active_std) else float("nan")
    information_ratio = (
        float((active_mean / active_std) * math.sqrt(periods_per_year))
        if np.isfinite(active_std) and active_std != 0.0
        else float("nan")
    )

    benchmark_var = float(aligned["benchmark_return"].var(ddof=0))
    if benchmark_var > 0.0 and np.isfinite(benchmark_var):
        beta = float(aligned["strategy_return"].cov(aligned["benchmark_return"], ddof=0) / benchmark_var)
    else:
        beta = float("nan")

    return {
        "aligned_observations": int(len(aligned)),
        "strategy_total_return": strategy_total_return,
        "benchmark_total_return": benchmark_total_return,
        "active_total_return": active_total_return,
        "relative_wealth_return": relative_wealth_return,
        "strategy_cagr": _safe_float(strategy_cagr),
        "benchmark_cagr": _safe_float(benchmark_cagr),
        "excess_cagr": excess_cagr,
        "active_return_mean": active_mean,
        "tracking_error": tracking_error,
        "information_ratio": information_ratio,
        "beta": beta,
    }
