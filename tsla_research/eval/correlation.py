from __future__ import annotations

import json
import struct
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


def correlation_matrix(frame: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Return a correlation matrix for all numeric columns in the frame."""

    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("No numeric columns available for correlation analysis")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return numeric.corr(method=method)


def _rgba_for_value(value: float) -> tuple[int, int, int, int]:
    if not np.isfinite(value):
        return (235, 235, 235, 255)
    clipped = float(max(min(value, 1.0), -1.0))
    if clipped >= 0.0:
        blend = clipped
        red = 255
        green = int(round(255 * (1.0 - blend)))
        blue = int(round(255 * (1.0 - blend)))
    else:
        blend = abs(clipped)
        red = int(round(255 * (1.0 - blend)))
        green = int(round(255 * (1.0 - blend)))
        blue = 255
    return red, green, blue, 255


def _write_png_rgba(path: Path, pixels: np.ndarray) -> None:
    if pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("PNG writer expects an RGBA image array")
    height, width, _ = pixels.shape
    raw = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))
    compressor = zlib.compressobj()
    compressed = compressor.compress(raw) + compressor.flush()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with path.open("wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        handle.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)))
        handle.write(chunk(b"IDAT", compressed))
        handle.write(chunk(b"IEND", b""))


def render_correlation_heatmap_png(corr: pd.DataFrame, output_path: str | Path, *, cell_size: int = 24) -> Path:
    """Render a correlation matrix to a lightweight PNG heatmap."""

    if corr.empty:
        raise ValueError("Cannot render an empty correlation matrix")

    matrix = corr.to_numpy(dtype=float)
    n_rows, n_cols = matrix.shape
    border = 1
    padding = 8
    width = n_cols * cell_size + 2 * padding
    height = n_rows * cell_size + 2 * padding
    canvas = np.full((height, width, 4), 255, dtype=np.uint8)

    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            value = float(matrix[row_idx, col_idx])
            color = _rgba_for_value(value)
            top = padding + row_idx * cell_size
            left = padding + col_idx * cell_size
            canvas[top : top + cell_size, left : left + cell_size] = color
            canvas[top : top + border, left : left + cell_size] = (0, 0, 0, 255)
            canvas[top : top + cell_size, left : left + border] = (0, 0, 0, 255)
            canvas[top + cell_size - border : top + cell_size, left : left + cell_size] = (0, 0, 0, 255)
            canvas[top : top + cell_size, left + cell_size - border : left + cell_size] = (0, 0, 0, 255)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_png_rgba(output, canvas)
    return output


def signal_benchmark_correlation(signals: pd.DataFrame, benchmark: pd.Series) -> pd.Series:
    """Compute correlation between each signal and a benchmark exposure series."""

    benchmark_name = benchmark.name or "benchmark"
    aligned = signals.join(benchmark.astype(float).rename(benchmark_name), how="inner")
    if aligned.empty:
        raise ValueError("No overlapping rows between signals and benchmark series")

    benchmark_values = aligned[benchmark_name]
    benchmark_std = float(benchmark_values.std(ddof=0))
    correlations: dict[str, float] = {}
    for column in signals.columns:
        if column not in aligned.columns:
            continue
        series = aligned[column]
        if series.dtype.kind not in "biufc":
            continue
        series_std = float(series.std(ddof=0))
        if series_std == 0.0 or benchmark_std == 0.0:
            correlations[column] = float("nan")
            continue
        correlations[column] = float(series.corr(benchmark_values))
    return pd.Series(correlations, dtype=float).sort_values(ascending=False)


def _top_correlation_pairs(corr: pd.DataFrame) -> list[dict[str, object]]:
    columns = list(corr.columns)
    pairs: list[dict[str, object]] = []
    for left_idx, left in enumerate(columns):
        for right in columns[left_idx + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value):
                pairs.append({"left": left, "right": right, "correlation": float(value)})
    pairs.sort(key=lambda item: abs(item["correlation"]), reverse=True)
    return pairs


def export_correlation_artifacts(
    output_dir: str | Path,
    frame: pd.DataFrame,
    *,
    name: str = "correlation_matrix",
    method: str = "pearson",
    top_n: int = 10,
) -> dict[str, object]:
    """Persist a correlation matrix in CSV/JSON/Markdown/PNG formats."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    corr = correlation_matrix(frame, method=method)
    csv_path = output_path / f"{name}.csv"
    json_path = output_path / f"{name}.json"
    md_path = output_path / f"{name}.md"
    png_path = output_path / f"{name}.png"

    corr.round(6).to_csv(csv_path)
    payload = {"name": name, "method": method, "matrix": corr.round(6).to_dict(orient="index")}
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    top_pairs = _top_correlation_pairs(corr)[:top_n]
    preview_lines = [
        f"# Correlation Heatmap Preview: {name}",
        "",
        f"- matrix shape: {corr.shape[0]} x {corr.shape[1]}",
        f"- method: {method}",
        "",
        "## Top absolute correlations",
    ]
    preview_list: list[str] = []
    if top_pairs:
        for pair in top_pairs:
            line = f"- {pair['left']} vs {pair['right']}: {pair['correlation']:.6f}"
            preview_lines.append(line)
            preview_list.append(line)
    else:
        preview_lines.append("- No pairwise correlations available")
        preview_list.append("No pairwise correlations available")

    md_path.write_text("\n".join(preview_lines) + "\n")
    render_correlation_heatmap_png(corr, png_path)

    summary = {
        "name": name,
        "method": method,
        "matrix_shape": [int(corr.shape[0]), int(corr.shape[1])],
        "columns": list(corr.columns),
        "top_correlations_preview": preview_list,
        "max_abs_correlation": float(max((abs(item["correlation"]) for item in top_pairs), default=float("nan"))),
        "heatmap_png": str(png_path),
    }

    return {"csv": csv_path, "json": json_path, "markdown": md_path, "png": png_path, "summary": summary}
