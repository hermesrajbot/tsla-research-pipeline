from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .registry import NoveltyTag


@dataclass(slots=True)
class StrategyCandidate:
    name: str
    description: str
    primitive_sources: tuple[str, ...]
    novelty_tag: NoveltyTag
    expected_behavior: str
    entry_rule: str
    exit_rule: str
    risk_controls: tuple[str, ...]
    parameter_grid: dict[str, list[object]]
    public_clone_like: bool = False
    clone_likelihood: float = 0.0
    eligible: bool = True
    source_papers: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    notes: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["novelty_tag"] = self.novelty_tag.value
        return payload


@dataclass(slots=True)
class CandidateSet:
    allowed: list[StrategyCandidate]
    rejected: list[StrategyCandidate]

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": [candidate.to_dict() for candidate in self.allowed],
            "rejected": [candidate.to_dict() for candidate in self.rejected],
            "allowed_count": len(self.allowed),
            "rejected_count": len(self.rejected),
        }
