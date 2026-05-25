from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Iterable, Sequence

from tsla_research.strategy.registry import CLONE_KEYWORDS, NoveltyTag


COMMON_PATTERNS = (
    "moving average crossover",
    "golden cross",
    "death cross",
    "rsi",
    "macd",
    "bollinger",
    "buy the dip",
    "breakout",
    "simple sentiment",
    "plain momentum",
    "trend following",
)

NICHE_HINTS = (
    "delivery",
    "policy",
    "analyst dispersion",
    "message-board",
    "attention decay",
    "short-squeeze",
    "supply-chain",
    "co-search",
    "narrative acceleration",
    "fundamental acceleration",
    "event-driven",
    "contradiction",
)


def _contains_pattern(text: str, pattern: str) -> bool:
    pattern = pattern.lower()
    if " " in pattern or len(pattern) > 4:
        return pattern in text
    return re.search(rf"\b{re.escape(pattern)}\b", text) is not None


@dataclass(slots=True)
class NoveltyAssessment:
    title: str
    novelty_tag: str
    eligible: bool
    clone_likelihood: float
    verdict: str
    rationale: str
    matched_patterns: tuple[str, ...] = ()
    source_titles: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class NoveltyMap:
    papers: Sequence[Any] = field(default_factory=tuple)

    def assess_text(self, title: str, description: str, primitives: Iterable[str] = ()) -> NoveltyAssessment:
        text = f"{title} {description} {' '.join(primitives)}".lower()
        matches: list[str] = []
        for pattern in COMMON_PATTERNS:
            if _contains_pattern(text, pattern):
                matches.append(pattern)
        for pattern in CLONE_KEYWORDS:
            if _contains_pattern(text, pattern) and pattern not in matches:
                matches.append(pattern)
        clone_likelihood = min(1.0, 0.15 * len(matches))
        if any(_contains_pattern(text, pattern) for pattern in COMMON_PATTERNS) or len(set(primitives)) < 2:
            novelty_tag = NoveltyTag.COMMON.value
        elif any(_contains_pattern(text, hint) for hint in NICHE_HINTS):
            novelty_tag = NoveltyTag.NOVEL_COMBINATION.value
        else:
            novelty_tag = NoveltyTag.NICHE.value
        eligible = novelty_tag != NoveltyTag.COMMON.value and clone_likelihood < 0.45 and len(set(primitives)) >= 2
        if clone_likelihood >= 0.6:
            verdict = "rejected-clone"
        elif eligible and novelty_tag == NoveltyTag.NOVEL_COMBINATION.value:
            verdict = "research-candidate"
        elif eligible:
            verdict = "niche-candidate"
        else:
            verdict = "baseline-only"
        if matches:
            rationale = f"Matched public-clone patterns: {', '.join(matches)}"
        elif verdict == "research-candidate":
            rationale = "Composite TSLA-specific primitive stack with low public clone similarity."
        elif verdict == "niche-candidate":
            rationale = "Partially public primitive mix; keep as a gated or filtered candidate."
        else:
            rationale = "Insufficient novelty or too similar to a common public pattern."
        return NoveltyAssessment(
            title=title,
            novelty_tag=novelty_tag,
            eligible=eligible,
            clone_likelihood=round(clone_likelihood, 3),
            verdict=verdict,
            rationale=rationale,
            matched_patterns=tuple(matches),
        )

    def assess_papers(self) -> list[NoveltyAssessment]:
        assessments: list[NoveltyAssessment] = []
        for paper in self.papers:
            title = getattr(paper, "title", "")
            description = " ".join(
                part or ""
                for part in (
                    getattr(paper, "core_idea", None),
                    getattr(paper, "tsla_relevance", None),
                    getattr(paper, "public_analog", None),
                    getattr(paper, "novelty_verdict", None),
                )
            )
            assessment = self.assess_text(title, description, getattr(paper, "primitives", ()))
            assessments.append(assessment)
        return assessments

    def summarize(self) -> dict[str, int]:
        summary: dict[str, int] = {}
        for assessment in self.assess_papers():
            summary[assessment.verdict] = summary.get(assessment.verdict, 0) + 1
        return summary
