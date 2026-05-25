from __future__ import annotations

from tsla_research.strategy.registry import DEFAULT_REGISTRY, NoveltyTag, StrategySpec, filter_research_strategies


def test_registry_filters_clone_like_strategies() -> None:
    allowed = DEFAULT_REGISTRY.allowed()
    rejected = DEFAULT_REGISTRY.rejected()

    assert any(spec.name == "baseline_momentum" for spec in allowed)
    assert any(spec.name == "moving_average_crossover_clone" for spec in rejected)
    assert all(spec.is_research_eligible() for spec in allowed)


def test_strategy_spec_requires_multiple_primitives_and_non_common_tag() -> None:
    common_spec = StrategySpec(
        name="simple_clone",
        description="Golden cross style moving average crossover",
        novelty_tag=NoveltyTag.COMMON,
        primitives=("moving_average", "crossover"),
        public_clone_like=True,
    )
    novel_spec = StrategySpec(
        name="novel_combo",
        description="A composite feature stack for TSLA",
        novelty_tag=NoveltyTag.NOVEL_COMBINATION,
        primitives=("momentum", "volume", "volatility"),
    )

    filtered = filter_research_strategies([common_spec, novel_spec])
    assert filtered == [novel_spec]
