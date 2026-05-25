from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_ready(asdict(value))
    if isinstance(value, pd.DataFrame):
        return value.round(6).to_dict(orient="index")
    if isinstance(value, pd.Series):
        return value.round(6).to_dict()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def export_summary(
    output_dir: str | Path,
    *,
    summary: dict[str, Any],
    correlation: pd.DataFrame | None = None,
    trade_log: pd.DataFrame | None = None,
    feature_preview: pd.DataFrame | None = None,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    report_dir = output_path / "report"
    data_dir = output_path / "data"
    backtest_dir = output_path / "backtest"
    report_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    backtest_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {key: _json_ready(value) for key, value in summary.items()}
    if correlation is not None:
        payload["correlation_matrix"] = correlation.round(6).to_dict(orient="index")
    if trade_log is not None:
        payload["trade_count"] = int(len(trade_log))
    if feature_preview is not None:
        payload["feature_columns"] = list(feature_preview.columns)
        payload["feature_rows"] = int(len(feature_preview))

    json_path = report_dir / "summary.json"
    md_path = report_dir / "summary.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))

    lines = [
        f"# {payload.get('ticker', 'TSLA')} Research Summary",
        "",
        "## Metadata",
    ]
    for key in ("ticker", "benchmark", "start", "end", "data_rows", "signal_name"):
        if key in payload:
            lines.append(f"- **{key}**: {payload[key]}")
    lines.append("")
    lines.append("## Performance")
    metrics = payload.get("metrics", {})
    if isinstance(metrics, dict):
        for key in ("cagr", "sharpe", "sortino", "max_drawdown", "win_rate", "turnover", "ending_equity", "total_return"):
            if key in metrics:
                lines.append(f"- **{key}**: {metrics[key]}")
    lines.append("")
    if "benchmark_relative_attribution" in payload:
        lines.append("## Benchmark-Relative Attribution")
        attribution = payload.get("benchmark_relative_attribution", {})
        if isinstance(attribution, dict):
            for key in ("aligned_observations", "strategy_total_return", "benchmark_total_return", "active_total_return", "relative_wealth_return", "strategy_cagr", "benchmark_cagr", "excess_cagr", "tracking_error", "information_ratio", "beta"):
                if key in attribution:
                    lines.append(f"- **{key}**: {attribution[key]}")
        lines.append("")
    if "factor_model" in payload or "factor_exposure" in payload:
        lines.append("## Econometric Factor Model")
        exposure = payload.get("factor_model", payload.get("factor_exposure", {}))
        if isinstance(exposure, dict):
            for key in (
                "target_col",
                "n_obs",
                "alpha",
                "intercept",
                "r2",
                "adj_r2",
                "residual_std",
                "dominant_factor",
                "interpretation",
            ):
                if key in exposure:
                    lines.append(f"- **{key}**: {exposure[key]}")
            for nested_key in ("importance_ranking", "coefficients", "standardized_coefficients", "t_stats", "p_values"):
                nested = exposure.get(nested_key, {})
                if isinstance(nested, dict) and nested:
                    lines.append(f"- **{nested_key}**:")
                    for factor, value in nested.items():
                        lines.append(f"  - {factor}: {value}")
                elif isinstance(nested, list) and nested:
                    lines.append(f"- **{nested_key}**: {nested}")
        lines.append("")
    if "correlation_artifacts" in payload:
        lines.append("## Correlation Heatmap Artifacts")
        artifacts = payload.get("correlation_artifacts", {})
        if isinstance(artifacts, dict):
            for key in ("csv", "json", "markdown", "png"):
                if key in artifacts:
                    lines.append(f"- **{key}**: {artifacts[key]}")
            summary_artifact = artifacts.get("summary", {})
            if isinstance(summary_artifact, dict):
                for key in ("matrix_shape", "max_abs_correlation", "heatmap_png"):
                    if key in summary_artifact:
                        lines.append(f"- **{key}**: {summary_artifact[key]}")
        lines.append("")
    lines.append("## Walk-Forward")
    walk_forward = payload.get("walk_forward", {})
    if isinstance(walk_forward, dict):
        for key in ("fold_count", "aggregate_metrics"):
            if key in walk_forward:
                lines.append(f"- **{key}**: {walk_forward[key]}")
    lines.append("")
    lines.append("## Statistical Tests")
    stats = payload.get("statistical_tests", {})
    if isinstance(stats, dict):
        for key in ("daily_return_t_stat", "daily_return_p_value", "daily_return_bootstrap_lower", "daily_return_bootstrap_upper", "trade_payoff_ratio", "average_holding_period", "turnover", "max_drawdown", "calmar_ratio"):
            if key in stats:
                lines.append(f"- **{key}**: {stats[key]}")
    lines.append("")
    lines.append("## Novelty")
    novelty = payload.get("strategy_novelty", {})
    if isinstance(novelty, dict):
        for key, value in novelty.items():
            lines.append(f"- **{key}**: {value}")
    lines.append("")
    if "corpus_index" in payload:
        lines.append("## Corpus Index")
        corpus_index = payload.get("corpus_index", {})
        if isinstance(corpus_index, dict):
            for key in ("paper_count", "novelty_summary", "primitive_summary", "artifacts"):
                if key in corpus_index:
                    lines.append(f"- **{key}**: {corpus_index[key]}")
        lines.append("")
    if "candidate_strategies" in payload:
        lines.append("## Candidate Strategies")
        candidates = payload.get("candidate_strategies", {})
        if isinstance(candidates, dict):
            for key in ("allowed_count", "rejected_count", "allowed_names", "rejected_names", "allowed_tags", "rejected_tags"):
                if key in candidates:
                    lines.append(f"- **{key}**: {candidates[key]}")
        lines.append("")
    if "paper_novelty_assessments" in payload:
        lines.append("## Paper Novelty Assessment")
        assessments = payload.get("paper_novelty_assessments", [])
        if isinstance(assessments, list):
            for item in assessments[:15]:
                if isinstance(item, dict):
                    lines.append(f"- {item.get('title', 'unknown')}: {item.get('verdict', 'unknown')} ({item.get('novelty_tag', 'unknown')})")
        lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- JSON summary: `{json_path}`")
    lines.append(f"- Markdown summary: `{md_path}`")
    md_path.write_text("\n".join(lines) + "\n")

    return {"json": json_path, "markdown": md_path}
