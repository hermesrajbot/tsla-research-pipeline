from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import pandas as pd


@runtime_checkable
class FactorDataProvider(Protocol):
    """Protocol for factor data sources used by the research pipeline."""

    def fetch(self, factor_names: Sequence[str], start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """Return a factor frame indexed by date."""


@dataclass(slots=True)
class NullFactorDataProvider:
    """Fallback provider used when no cloud or local factor source is configured."""

    provider_name: str = "null"

    def fetch(self, factor_names: Sequence[str], start: str | None = None, end: str | None = None) -> pd.DataFrame:
        frame = pd.DataFrame(columns=list(factor_names))
        frame.index = pd.DatetimeIndex([], name="date")
        frame.attrs["provider"] = self.provider_name
        frame.attrs["start"] = start
        frame.attrs["end"] = end
        return frame


@dataclass(slots=True)
class LocalCSVFactorDataProvider:
    """Load factor data from a local CSV file.

    The file may include either a dedicated ``date_column`` or a date-like index
    in the first column. Only the requested factor columns are returned.
    """

    csv_path: Path | str
    date_column: str | None = "date"

    def fetch(self, factor_names: Sequence[str], start: str | None = None, end: str | None = None) -> pd.DataFrame:
        path = Path(self.csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Factor CSV not found: {path}")

        frame = pd.read_csv(path)
        if self.date_column and self.date_column in frame.columns:
            frame[self.date_column] = pd.to_datetime(frame[self.date_column], utc=False)
            frame = frame.set_index(self.date_column)
        elif not isinstance(frame.index, pd.DatetimeIndex):
            first_column = frame.columns[0]
            frame[first_column] = pd.to_datetime(frame[first_column], errors="raise", utc=False)
            frame = frame.set_index(first_column)

        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=False), name=frame.index.name or "date")
        frame = frame.sort_index()

        factor_list = list(factor_names)
        if not factor_list:
            factor_list = [column for column in frame.columns if column != self.date_column]
        missing = [name for name in factor_list if name not in frame.columns]
        if missing:
            raise KeyError(f"Missing requested factor columns: {missing}")

        result = frame.loc[:, factor_list].copy()
        if start is not None:
            result = result.loc[result.index >= pd.Timestamp(start)]
        if end is not None:
            result = result.loc[result.index <= pd.Timestamp(end)]
        result.attrs["provider"] = "local_csv"
        result.attrs["source"] = str(path)
        result.attrs["start"] = start
        result.attrs["end"] = end
        return result


@dataclass(slots=True)
class RemoteFactorDataProvider:
    """Stub for a remote/cloud factor data service.

    This class intentionally does not require credentials today; it simply
    carries the configuration needed for a future implementation.
    """

    base_url: str
    api_key: str | None = None
    provider_name: str = "remote_stub"

    def fetch(self, factor_names: Sequence[str], start: str | None = None, end: str | None = None) -> pd.DataFrame:
        frame = pd.DataFrame(columns=list(factor_names))
        frame.index = pd.DatetimeIndex([], name="date")
        frame.attrs["provider"] = self.provider_name
        frame.attrs["base_url"] = self.base_url
        frame.attrs["start"] = start
        frame.attrs["end"] = end
        frame.attrs["configured"] = bool(self.base_url)
        return frame


@dataclass(slots=True)
class FactorDataService:
    """Convenience wrapper around an optional factor provider."""

    provider: FactorDataProvider | None = None

    def fetch(self, factor_names: Sequence[str], start: str | None = None, end: str | None = None) -> pd.DataFrame:
        provider = self.provider or NullFactorDataProvider()
        return provider.fetch(factor_names, start=start, end=end)
