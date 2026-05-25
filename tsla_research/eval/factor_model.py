from __future__ import annotations

from math import erf, sqrt
from typing import Iterable

import numpy as np
import pandas as pd

from tsla_research.eval.metrics import annualized_cagr


def _safe_float(value: float) -> float:
    return float(value) if np.isfinite(value) else float("nan")


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _two_sided_p_value(t_stat: float) -> float:
    if not np.isfinite(t_stat):
        return float("nan")
    p_value = 2.0 * (1.0 - _normal_cdf(abs(float(t_stat))))
    return float(min(max(p_value, 0.0), 1.0))


def _adjusted_r2(r2: float, n_obs: int, n_predictors: int) -> float:
    if not np.isfinite(r2) or n_obs <= n_predictors + 1:
        return float("nan")
    return float(1.0 - (1.0 - r2) * (n_obs - 1) / (n_obs - n_predictors - 1))


def _design_matrices(aligned: pd.DataFrame, target_col: str, factor_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = aligned[target_col].to_numpy(dtype=float)
    x = aligned[factor_cols].to_numpy(dtype=float)
    intercept = np.ones((len(aligned), 1), dtype=float)
    design = np.column_stack([intercept, x])
    return y, x, design


def _standardized_coefficients(aligned: pd.DataFrame, target_col: str, factor_cols: list[str], coeffs: np.ndarray) -> dict[str, float]:
    target_std = float(aligned[target_col].std(ddof=0))
    standardized: dict[str, float] = {}
    for idx, factor in enumerate(factor_cols, start=1):
        factor_std = float(aligned[factor].std(ddof=0))
        if target_std == 0.0 or factor_std == 0.0 or not np.isfinite(target_std) or not np.isfinite(factor_std):
            standardized[factor] = float("nan")
        else:
            standardized[factor] = float(coeffs[idx] * factor_std / target_std)
    return standardized


def _covariance_matrices(design: np.ndarray, residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_obs, n_params = design.shape
    dof = max(n_obs - n_params, 1)
    xtx_inv = np.linalg.pinv(design.T @ design)
    sse = float(np.sum(np.square(residuals)))
    sigma2 = sse / dof if dof > 0 else float("nan")
    classical_cov = xtx_inv * sigma2

    # HC1 robust covariance approximation.
    u2 = np.square(residuals)
    meat = design.T @ (design * u2[:, None])
    robust_cov = xtx_inv @ meat @ xtx_inv
    if n_obs > n_params:
        robust_cov *= n_obs / (n_obs - n_params)
    return classical_cov, robust_cov


def _series_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": _safe_float(float(np.mean(values))),
        "std": _safe_float(float(np.std(values, ddof=0))),
        "min": _safe_float(float(np.min(values))),
        "max": _safe_float(float(np.max(values))),
        "rmse": _safe_float(float(np.sqrt(np.mean(np.square(values))))),
        "mae": _safe_float(float(np.mean(np.abs(values)))),
    }


def fit_factor_model(
    frame: pd.DataFrame,
    *,
    target_col: str,
    factor_cols: Iterable[str] | None = None,
) -> dict[str, object]:
    """Fit a multi-factor econometric model using OLS.

    The implementation is dependency-light and returns standard and robust
    inference statistics, making it suitable for offline synthetic tests as well
    as live research summaries.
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
        raise ValueError("No overlapping non-null rows available for factor model fitting")

    y, _x, design = _design_matrices(aligned, target_col, factor_cols)
    coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
    predictions = design @ coeffs
    residuals = y - predictions

    ss_res = float(np.sum(np.square(residuals)))
    ss_tot = float(np.sum(np.square(y - y.mean())))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else float("nan")
    else:
        r2 = float(1.0 - ss_res / ss_tot)
    adj_r2 = _adjusted_r2(r2, len(aligned), len(factor_cols))

    standardized = _standardized_coefficients(aligned, target_col, factor_cols, coeffs)
    classical_cov, robust_cov = _covariance_matrices(design, residuals)
    classical_se = np.sqrt(np.clip(np.diag(classical_cov), a_min=0.0, a_max=None))
    robust_se = np.sqrt(np.clip(np.diag(robust_cov), a_min=0.0, a_max=None))

    coefficients = {factor: float(coeffs[idx]) for idx, factor in enumerate(factor_cols, start=1)}
    t_stats: dict[str, float] = {}
    p_values: dict[str, float] = {}
    robust_t_stats: dict[str, float] = {}
    robust_p_values: dict[str, float] = {}
    robust_standard_errors: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    alpha_se = float(classical_se[0]) if len(classical_se) else float("nan")
    alpha_robust_se = float(robust_se[0]) if len(robust_se) else float("nan")

    for idx, factor in enumerate(factor_cols, start=1):
        se = float(classical_se[idx]) if idx < len(classical_se) else float("nan")
        robust = float(robust_se[idx]) if idx < len(robust_se) else float("nan")
        standard_errors[factor] = se
        robust_standard_errors[factor] = robust
        beta = coefficients[factor]
        t_stats[factor] = float(beta / se) if np.isfinite(se) and se != 0.0 else float("nan")
        robust_t_stats[factor] = float(beta / robust) if np.isfinite(robust) and robust != 0.0 else float("nan")
        p_values[factor] = _two_sided_p_value(t_stats[factor])
        robust_p_values[factor] = _two_sided_p_value(robust_t_stats[factor])

    residual_stats = _series_stats(residuals)
    residual_std = residual_stats["std"]

    importance_ranking = sorted(
        factor_cols,
        key=lambda factor: (0.0 if np.isnan(standardized[factor]) else abs(standardized[factor])),
        reverse=True,
    )
    dominant_factor = importance_ranking[0] if importance_ranking else None
    dominant_direction = None
    if dominant_factor is not None and np.isfinite(standardized[dominant_factor]):
        dominant_direction = "positive" if standardized[dominant_factor] >= 0 else "negative"

    alpha = float(coeffs[0])
    alpha_t_stat = float(alpha / alpha_se) if np.isfinite(alpha_se) and alpha_se != 0.0 else float("nan")
    alpha_robust_t_stat = float(alpha / alpha_robust_se) if np.isfinite(alpha_robust_se) and alpha_robust_se != 0.0 else float("nan")

    if dominant_factor is None:
        interpretation = (
            f"No factor ranking available; model alpha is {alpha:.6f} and explains {r2:.3f} of variance."
        )
    else:
        interpretation = (
            f"Largest absolute standardized exposure is {dominant_factor} ({dominant_direction}); "
            f"model explains {r2:.3f} of variance (adj. R² {adj_r2:.3f}) with alpha {alpha:.6f}."
        )

    return {
        "target_col": target_col,
        "factor_cols": factor_cols,
        "n_obs": int(len(aligned)),
        "alpha": alpha,
        "intercept": alpha,
        "coefficients": coefficients,
        "standardized_coefficients": standardized,
        "t_stats": t_stats,
        "p_values": p_values,
        "robust_standard_errors": robust_standard_errors,
        "robust_t_stats": robust_t_stats,
        "robust_p_values": robust_p_values,
        "alpha_standard_error": alpha_se,
        "alpha_robust_standard_error": alpha_robust_se,
        "alpha_t_stat": alpha_t_stat,
        "alpha_robust_t_stat": alpha_robust_t_stat,
        "r2": _safe_float(r2),
        "adj_r2": _safe_float(adj_r2),
        "residual_mean": residual_stats["mean"],
        "residual_std": residual_std,
        "residual_min": residual_stats["min"],
        "residual_max": residual_stats["max"],
        "residual_rmse": residual_stats["rmse"],
        "residual_mae": residual_stats["mae"],
        "explained_variance": _safe_float(r2),
        "importance_ranking": importance_ranking,
        "dominant_factor": dominant_factor,
        "interpretation": interpretation,
        "model_matrix_rank": int(np.linalg.matrix_rank(design)),
    }


def factor_exposure_summary(
    frame: pd.DataFrame,
    *,
    target_col: str,
    factor_cols: list[str] | tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Backward-compatible wrapper for the richer econometric factor model."""

    return fit_factor_model(frame, target_col=target_col, factor_cols=factor_cols)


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
    tracking_error = float(active_std * sqrt(periods_per_year)) if np.isfinite(active_std) else float("nan")
    information_ratio = (
        float((active_mean / active_std) * sqrt(periods_per_year))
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
