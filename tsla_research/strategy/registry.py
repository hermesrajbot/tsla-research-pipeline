from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum


class NoveltyTag(str, Enum):
    COMMON = "common"
    NICHE = "niche"
    NOVEL_COMBINATION = "novel-combination"


CLONE_KEYWORDS = (
    "golden cross",
    "death cross",
    "rsi",
    "macd",
    "bollinger",
    "moving average crossover",
    "buy the dip",
    "breakout",
)


@dataclass(slots=True)
class StrategySpec:
    name: str
    description: str
    novelty_tag: NoveltyTag
    primitives: tuple[str, ...]
    public_clone_like: bool = False
    tags: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def clone_likelihood(self) -> bool:
        text = f"{self.name} {self.description}".lower()
        return self.public_clone_like or any(keyword in text for keyword in CLONE_KEYWORDS)

    def is_research_eligible(self) -> bool:
        if self.clone_likelihood():
            return False
        if self.novelty_tag == NoveltyTag.COMMON:
            return False
        return len(set(self.primitives)) >= 2


class StrategyRegistry:
    def __init__(self) -> None:
        self._strategies: dict[str, StrategySpec] = {}

    def register(self, spec: StrategySpec) -> None:
        self._strategies[spec.name] = spec

    def get(self, name: str) -> StrategySpec:
        return self._strategies[name]

    def list(self) -> list[StrategySpec]:
        return [self._strategies[name] for name in sorted(self._strategies)]

    def allowed(self) -> list[StrategySpec]:
        return [spec for spec in self.list() if spec.is_research_eligible()]

    def rejected(self) -> list[StrategySpec]:
        return [spec for spec in self.list() if not spec.is_research_eligible()]


DEFAULT_REGISTRY = StrategyRegistry()
DEFAULT_REGISTRY.register(
    StrategySpec(
        name="baseline_momentum",
        description="A simple multi-horizon trend-following baseline used for scaffold validation.",
        novelty_tag=NoveltyTag.NICHE,
        primitives=("momentum", "trend", "volatility_filter"),
        tags=("baseline", "demo"),
    )
)
DEFAULT_REGISTRY.register(
    StrategySpec(
        name="moving_average_crossover_clone",
        description="A plain moving average crossover strategy that resembles common online examples.",
        novelty_tag=NoveltyTag.COMMON,
        primitives=("moving_average", "crossover"),
        public_clone_like=True,
        tags=("excluded",),
    )
)
DEFAULT_REGISTRY.register(
    StrategySpec(
        name="earnings_drift_plus_volume",
        description="Combines event drift and volume confirmation into a TSLA-specific composite signal.",
        novelty_tag=NoveltyTag.NOVEL_COMBINATION,
        primitives=("event_drift", "volume", "momentum"),
        tags=("research_candidate",),
    )
)


def filter_research_strategies(strategies: Iterable[StrategySpec]) -> list[StrategySpec]:
    return [spec for spec in strategies if spec.is_research_eligible()]
