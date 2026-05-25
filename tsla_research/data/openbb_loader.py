from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


class OpenBBUnavailableError(RuntimeError):
    """Raised when OpenBB is not installed or its adapter is unavailable."""


@dataclass(slots=True)
class OpenBBSnapshot:
    ticker: str
    available: bool
    message: str
    datasets: dict[str, pd.DataFrame] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _import_openbb() -> Any:
    try:
        import openbb  # type: ignore

        return openbb
    except Exception as exc:  # pragma: no cover - environment dependent
        raise OpenBBUnavailableError(
            "OpenBB is not installed. Supplementary data will be skipped."
        ) from exc


def load_supplementary_data(ticker: str) -> OpenBBSnapshot:
    """Attempt to fetch supplementary data via OpenBB.

    This adapter is intentionally defensive: it returns an empty snapshot if
    OpenBB is unavailable or if the local API surface differs from the expected
    one.
    """

    try:
        openbb = _import_openbb()
    except OpenBBUnavailableError as exc:
        return OpenBBSnapshot(ticker=ticker, available=False, message=str(exc))

    datasets: dict[str, pd.DataFrame] = {}
    metadata: dict[str, Any] = {"provider": "openbb"}
    message = "OpenBB imported, but no dataset calls were executed."

    # Best-effort adapter: use whichever API surfaces are available.
    try:  # pragma: no cover - depends on installed OpenBB version
        obb = getattr(openbb, "obb", openbb)
        price_api = getattr(getattr(obb, "equity", None), "price", None)
        if price_api is not None and hasattr(price_api, "historical"):
            hist = price_api.historical(symbol=ticker)
            if hasattr(hist, "to_df"):
                datasets["historical"] = hist.to_df()
            elif isinstance(hist, pd.DataFrame):
                datasets["historical"] = hist
        news_api = getattr(obb, "news", None)
        if news_api is not None and hasattr(news_api, "search"):
            news = news_api.search(query=ticker)
            if hasattr(news, "to_df"):
                datasets["news"] = news.to_df()
            elif isinstance(news, pd.DataFrame):
                datasets["news"] = news
        message = "OpenBB data collected successfully." if datasets else message
    except Exception as exc:
        metadata["error"] = str(exc)
        message = f"OpenBB adapter encountered an error and returned partial results: {exc}"

    return OpenBBSnapshot(
        ticker=ticker,
        available=True,
        message=message,
        datasets=datasets,
        metadata=metadata,
    )
