from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, cast

from .novelty_map import NoveltyAssessment, NoveltyMap

CORPUS_ROOT = Path("/opt/data/tsla_research_package")
CORPUS_FILES = (
    "01_paper_corpus.md",
    "02_novelty_cross_reference.md",
)
IDEATION_FILE = "04_strategy_ideation.md"

SECTION_RE = re.compile(r"^##\s+(?P<section>.+?)\s*$")
TITLE_RE = re.compile(r"^###\s+(?P<title>.+?)\s*$")
FIELD_RE = re.compile(r"^[-*]\s+(?P<key>[A-Za-z0-9 /()\-+&]+):\s*(?P<value>.*)$")
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
URL_RE = re.compile(r"https?://\S+")
DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")

PRIMITIVE_TAXONOMY: dict[str, tuple[str, ...]] = {
    "momentum": ("momentum", "trend", "time series momentum", "winners and losers", "factor momentum"),
    "event_surprise": ("earnings surprise", "delivery surprise", "post-earnings", "post event", "event drift", "announcement drift"),
    "attention": ("attention", "sentiment", "search", "google trends", "message boards", "twitter", "news tone"),
    "options_skew": ("options", "implied vol", "implied-vol", "skew", "put-call parity", "option volume", "call volume"),
    "fundamentals": ("fundamental", "earnings", "cash flows", "accruals", "analyst", "revisions", "financial statement", "margin", "fcf"),
    "regime_filter": ("regime", "state machine", "gate", "switcher", "policy", "macro", "volatility regime", "earnings proximity"),
    "seasonality": ("seasonality", "calendar", "day of week", "month end", "holiday"),
    "cross_section": ("cross-section", "ranking", "relative strength", "dispersion", "spread", "contrast"),
    "lead_lag": ("lead-lag", "peer", "supplier", "co-search", "ecosystem", "lag", "contagion"),
    "volume_liquidity": ("volume", "liquidity", "short interest", "squeeze", "beta", "high-volume"),
    "policy": ("policy", "rates", "oil", "gas", "uncertainty", "federal", "macro context"),
    "narrative": ("narrative", "tone", "media", "headline", "story", "language"),
    "innovation": ("innovation", "r&d", "product-cycle", "durability"),
}

PRIMITIVE_PRIORITY = (
    "event_surprise",
    "fundamentals",
    "attention",
    "options_skew",
    "regime_filter",
    "lead_lag",
    "cross_section",
    "volume_liquidity",
    "policy",
    "narrative",
    "momentum",
    "seasonality",
    "innovation",
)


@dataclass(slots=True)
class PaperEntry:
    title: str
    source: str | None = None
    year: int | None = None
    url: str | None = None
    doi: str | None = None
    research_theme: str | None = None
    core_idea: str | None = None
    tsla_relevance: str | None = None
    public_analog: str | None = None
    novelty_verdict: str | None = None
    primitives: tuple[str, ...] = ()
    novelty_label: str | None = None
    source_file: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class IdeationNote:
    title: str
    description: str
    inputs: tuple[str, ...]
    novelty: str
    tsla_fit: str | None = None
    source_file: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class PaperCorpusIndex:
    entries: list[PaperEntry]
    source_files: tuple[str, ...]
    notes: list[IdeationNote] = field(default_factory=list)

    def novelty_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            label = entry.novelty_label or _classify_novelty_text(entry.novelty_verdict or entry.public_analog or "")
            counts[label] = counts.get(label, 0) + 1
        return counts

    def primitive_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            for primitive in entry.primitives:
                counts[primitive] = counts.get(primitive, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def _classify_novelty_text(text: str) -> str:
    lowered = text.lower()
    if "novel combination" in lowered:
        return "novel-combination"
    if "high novelty" in lowered:
        return "novel"
    if "niche" in lowered:
        return "niche"
    if "common" in lowered or "commoditized" in lowered:
        return "common"
    return "unknown"


def infer_primitives(*parts: str | None) -> tuple[str, ...]:
    text = " ".join(part or "" for part in parts).lower()
    primitives: list[str] = []
    for primitive in PRIMITIVE_PRIORITY:
        keywords = PRIMITIVE_TAXONOMY[primitive]
        if any(keyword in text for keyword in keywords):
            primitives.append(primitive)
    return tuple(primitives)


def _parse_source(source: str) -> tuple[str | None, int | None, str | None, str | None]:
    year_match = YEAR_RE.search(source)
    doi_match = DOI_RE.search(source)
    url_match = URL_RE.search(source)
    year = int(year_match.group(1)) if year_match else None
    doi = doi_match.group(0) if doi_match else None
    url = url_match.group(0) if url_match else None
    return source or None, year, url, doi


def _iter_sections(text: str) -> Iterator[tuple[str, list[str]]]:
    current_section = ""
    current_title: str | None = None
    current_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        section_match = SECTION_RE.match(line)
        if section_match and not line.startswith("###"):
            current_section = section_match.group("section").strip()
            continue
        title_match = TITLE_RE.match(line)
        if title_match:
            if current_title is not None:
                yield current_title, [f"__section__:{current_section}"] + current_lines
            current_title = title_match.group("title").strip()
            current_lines = []
            continue
        if current_title is not None:
            current_lines.append(line)
    if current_title is not None:
        yield current_title, [f"__section__:{current_section}"] + current_lines


def _parse_entry(title: str, lines: list[str], source_file: str) -> PaperEntry:
    section = None
    fields: dict[str, str] = {}
    for line in lines:
        if line.startswith("__section__:"):
            section = line.split(":", 1)[1].strip() or None
            continue
        match = FIELD_RE.match(line)
        if match:
            fields[_normalize_key(match.group("key"))] = match.group("value").strip()
    source = fields.get("source")
    year = None
    url = None
    doi = None
    if source:
        source, year, url, doi = _parse_source(source)
    if not year:
        year_match = YEAR_RE.search(" ".join(fields.values()))
        year = int(year_match.group(1)) if year_match else None
    if not url and "url" in fields:
        url = fields["url"]
    if not doi:
        for value in fields.values():
            match = DOI_RE.search(value)
            if match:
                doi = match.group(0)
                break
    primitives = infer_primitives(title, fields.get("core_idea"), fields.get("tsla_relevance"), fields.get("public_analog"), fields.get("novelty_verdict"), fields.get("label"), section)
    novelty_label = fields.get("novelty_verdict") or fields.get("label")
    return PaperEntry(
        title=title,
        source=source,
        year=year,
        url=url,
        doi=doi,
        research_theme=section,
        core_idea=fields.get("core_idea"),
        tsla_relevance=fields.get("tsla_relevance") or fields.get("tsla_angle"),
        public_analog=fields.get("public_analog") or fields.get("public_analogs"),
        novelty_verdict=fields.get("novelty_verdict") or fields.get("why"),
        primitives=primitives,
        novelty_label=_classify_novelty_text(novelty_label or ""),
        source_file=source_file,
        extra={key: value for key, value in fields.items() if key not in {"source", "core_idea", "tsla_relevance", "tsla_angle", "public_analog", "public_analogs", "novelty_verdict", "label"}},
    )


def load_paper_corpus(corpus_root: str | Path = CORPUS_ROOT) -> list[PaperEntry]:
    root = Path(corpus_root)
    entries_by_title: dict[str, PaperEntry] = {}
    order: list[str] = []
    for filename in CORPUS_FILES:
        path = root / filename
        if not path.exists():
            continue
        text = path.read_text()
        for title, lines in _iter_sections(text):
            entry = _parse_entry(title, lines, path.name)
            key = title.strip().lower()
            if key not in entries_by_title:
                entries_by_title[key] = entry
                order.append(key)
                continue
            existing = entries_by_title[key]
            merged = PaperEntry(
                title=existing.title,
                source=existing.source or entry.source,
                year=existing.year or entry.year,
                url=existing.url or entry.url,
                doi=existing.doi or entry.doi,
                research_theme=existing.research_theme or entry.research_theme,
                core_idea=existing.core_idea or entry.core_idea,
                tsla_relevance=existing.tsla_relevance or entry.tsla_relevance,
                public_analog=existing.public_analog or entry.public_analog,
                novelty_verdict=existing.novelty_verdict or entry.novelty_verdict,
                primitives=tuple(dict.fromkeys((*existing.primitives, *entry.primitives))),
                novelty_label=existing.novelty_label if existing.novelty_label != "unknown" else entry.novelty_label,
                source_file=existing.source_file or entry.source_file,
                extra={**entry.extra, **existing.extra},
            )
            entries_by_title[key] = merged
    return [entries_by_title[key] for key in order]


def load_ideation_notes(corpus_root: str | Path = CORPUS_ROOT) -> list[IdeationNote]:
    path = Path(corpus_root) / IDEATION_FILE
    if not path.exists():
        return []
    text = path.read_text()
    notes: list[IdeationNote] = []
    current_title: str | None = None
    current_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## "):
            if current_title is not None:
                notes.append(_parse_note(current_title, current_lines, path.name))
            current_title = line[3:].strip()
            current_lines = []
            continue
        if current_title is not None:
            current_lines.append(line)
    if current_title is not None:
        notes.append(_parse_note(current_title, current_lines, path.name))
    return notes


def _parse_note(title: str, lines: list[str], source_file: str) -> IdeationNote:
    fields: dict[str, str] = {}
    description_lines: list[str] = []
    for line in lines:
        match = FIELD_RE.match(line)
        if match:
            fields[_normalize_key(match.group("key"))] = match.group("value").strip()
        else:
            description_lines.append(line.lstrip("- "))
    description = " ".join(description_lines).strip()
    inputs = tuple(part.strip() for part in re.split(r"[,/]+", fields.get("inputs", "")) if part.strip())
    novelty = fields.get("novelty") or fields.get("why") or ""
    tsla_fit = fields.get("tsla_fit") or fields.get("tsla angle") or fields.get("tsla_angle")
    if not inputs:
        inputs = infer_primitives(title, description, novelty)
    return IdeationNote(title=title, description=description, inputs=inputs, novelty=novelty, tsla_fit=tsla_fit, source_file=source_file)


def build_corpus_index(corpus_root: str | Path = CORPUS_ROOT) -> PaperCorpusIndex:
    entries = load_paper_corpus(corpus_root)
    notes = load_ideation_notes(corpus_root)
    return PaperCorpusIndex(entries=entries, source_files=tuple(CORPUS_FILES + (IDEATION_FILE,)), notes=notes)


def build_corpus_payload(index: PaperCorpusIndex) -> dict[str, object]:
    return {
        "source_files": list(index.source_files),
        "paper_count": len(index.entries),
        "novelty_summary": index.novelty_summary(),
        "primitive_summary": index.primitive_summary(),
        "entries": [entry.to_dict() for entry in index.entries],
        "ideation_notes": [note.to_dict() for note in index.notes],
    }


def build_corpus_markdown(index: PaperCorpusIndex) -> str:
    lines = ["# TSLA Research Corpus Index", "", "## Summary"]
    payload = build_corpus_payload(index)
    lines.append(f"- Papers parsed: {payload['paper_count']}")
    source_files = cast(list[str], payload["source_files"])
    lines.append(f"- Source files: {', '.join(source_files)}")
    lines.append("")
    lines.append("## Novelty Summary")
    for label, count in sorted(index.novelty_summary().items()):
        lines.append(f"- {label}: {count}")
    lines.append("")
    lines.append("## Primitive Summary")
    for primitive, count in sorted(index.primitive_summary().items()):
        lines.append(f"- {primitive}: {count}")
    lines.append("")
    lines.append("## Papers")
    for entry in index.entries:
        lines.append(f"### {entry.title}")
        lines.append(f"- Source file: {entry.source_file or ''}")
        if entry.source:
            lines.append(f"- Source: {entry.source}")
        if entry.research_theme:
            lines.append(f"- Theme: {entry.research_theme}")
        if entry.core_idea:
            lines.append(f"- Core idea: {entry.core_idea}")
        if entry.tsla_relevance:
            lines.append(f"- TSLA relevance: {entry.tsla_relevance}")
        if entry.public_analog:
            lines.append(f"- Public analog: {entry.public_analog}")
        if entry.novelty_verdict:
            lines.append(f"- Novelty: {entry.novelty_verdict}")
        if entry.primitives:
            lines.append(f"- Primitives: {', '.join(entry.primitives)}")
        lines.append("")
    if index.notes:
        lines.append("## Strategy Ideation Notes")
        for note in index.notes:
            lines.append(f"### {note.title}")
            if note.description:
                lines.append(f"- Description: {note.description}")
            if note.inputs:
                lines.append(f"- Inputs: {', '.join(note.inputs)}")
            if note.novelty:
                lines.append(f"- Novelty: {note.novelty}")
            if note.tsla_fit:
                lines.append(f"- TSLA fit: {note.tsla_fit}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_corpus_artifacts(
    output_dir: str | Path,
    index: PaperCorpusIndex,
    *,
    filename_prefix: str = "corpus_index",
) -> dict[str, Path]:
    output_path = Path(output_dir)
    research_dir = output_path / "research"
    research_dir.mkdir(parents=True, exist_ok=True)
    json_path = research_dir / f"{filename_prefix}.json"
    md_path = research_dir / f"{filename_prefix}.md"
    payload = build_corpus_payload(index)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    md_path.write_text(build_corpus_markdown(index))
    return {"json": json_path, "markdown": md_path}


def build_novelty_summary(index: PaperCorpusIndex) -> list[NoveltyAssessment]:
    assessor = NoveltyMap(tuple(index.entries))
    return assessor.assess_papers()
