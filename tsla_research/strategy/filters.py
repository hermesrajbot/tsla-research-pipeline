from __future__ import annotations

import re

from .candidates import StrategyCandidate
from .registry import NoveltyTag


def _contains_pattern(text: str, pattern: str) -> bool:
    pattern = pattern.lower()
    if " " in pattern or len(pattern) > 4:
        return pattern in text
    return re.search(rf"\b{re.escape(pattern)}\b", text) is not None


def is_public_clone(candidate: StrategyCandidate) -> bool:
    text = f"{candidate.name} {candidate.description} {candidate.expected_behavior} {candidate.entry_rule} {candidate.exit_rule}".lower()
    clone_keywords = (
        "moving average",
        "golden cross",
        "death cross",
        "rsi",
        "macd",
        "bollinger",
        "breakout",
        "buy the dip",
        "plain momentum",
        "simple sentiment",
    )
    if candidate.public_clone_like:
        return True
    return any(_contains_pattern(text, keyword) for keyword in clone_keywords)


def is_research_candidate(candidate: StrategyCandidate) -> bool:
    if is_public_clone(candidate):
        return False
    if candidate.novelty_tag == NoveltyTag.COMMON:
        return False
    return candidate.eligible and len(set(candidate.primitive_sources)) >= 2


def filter_research_candidates(candidates: list[StrategyCandidate]) -> tuple[list[StrategyCandidate], list[StrategyCandidate]]:
    allowed = [candidate for candidate in candidates if is_research_candidate(candidate)]
    rejected = [candidate for candidate in candidates if candidate not in allowed]
    return allowed, rejected
