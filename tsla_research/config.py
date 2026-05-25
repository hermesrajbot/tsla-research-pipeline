from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PipelineConfig:
    """Configuration for a single research run."""

    ticker: str = "TSLA"
    benchmark_ticker: str = "SPY"
    start: str | None = None
    end: str | None = None
    output_dir: Path = Path("./outputs")
    cost_bps: float = 5.0
    slippage_bps: float = 5.0
    initial_capital: float = 1.0
    allow_short: bool = True
    feature_windows: tuple[int, ...] = (5, 10, 20, 60)
    label_horizons: tuple[int, ...] = (1, 5, 20)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data

    @classmethod
    def from_args(
        cls,
        ticker: str,
        output_dir: str | Path,
        start: str | None = None,
        end: str | None = None,
        benchmark_ticker: str = "SPY",
        cost_bps: float = 5.0,
        slippage_bps: float = 5.0,
    ) -> "PipelineConfig":
        return cls(
            ticker=ticker.upper(),
            benchmark_ticker=benchmark_ticker.upper(),
            start=start,
            end=end,
            output_dir=Path(output_dir),
            cost_bps=cost_bps,
            slippage_bps=slippage_bps,
        )
