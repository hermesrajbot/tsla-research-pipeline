from __future__ import annotations

from pathlib import Path
from typing import cast

from tsla_research.cli import main, run_pipeline
from tsla_research.config import PipelineConfig
from tsla_research.research.paper_corpus import build_corpus_index, load_paper_corpus
from tsla_research.strategy.generator import generate_candidate_strategies, save_candidate_artifacts


def test_load_paper_corpus_parses_metadata_and_primitives() -> None:
    entries = load_paper_corpus()
    assert len(entries) >= 30

    paper = next(entry for entry in entries if entry.title == "Time series momentum")
    assert paper.year == 2012
    assert paper.doi == "10.1016/j.jfineco.2011.11.003"
    assert paper.source_file == "01_paper_corpus.md"
    assert "momentum" in paper.primitives
    assert paper.novelty_label == "common"


def test_generate_candidate_strategies_keeps_novel_candidates_and_rejects_clones(tmp_path: Path) -> None:
    index = build_corpus_index()
    candidates = generate_candidate_strategies()

    allowed_names = {candidate.name for candidate in candidates.allowed}
    rejected_names = {candidate.name for candidate in candidates.rejected}

    assert "attention_options_skew_contradiction" in allowed_names
    assert "delivery_surprise_policy_gate" in allowed_names
    assert "moving_average_crossover_clone" in rejected_names
    assert all(candidate.novelty_tag.value != "common" for candidate in candidates.allowed)

    artifacts = save_candidate_artifacts(tmp_path, candidates, corpus_index=index)
    assert artifacts["json"].exists()
    assert artifacts["markdown"].exists()


def test_cli_build_corpus_and_generate_candidates_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "artifacts"
    corpus_root = "/opt/data/tsla_research_package"

    assert main(["build-corpus", "--output-dir", str(output_dir), "--corpus-root", corpus_root]) == 0
    assert main(["generate-candidates", "--output-dir", str(output_dir), "--corpus-root", corpus_root]) == 0

    assert (output_dir / "research" / "corpus_index.json").exists()
    assert (output_dir / "research" / "corpus_index.md").exists()
    assert (output_dir / "research" / "candidate_strategies.json").exists()
    assert (output_dir / "research" / "candidate_strategies.md").exists()


def test_pipeline_summary_includes_research_artifacts(tmp_path: Path, synthetic_ohlcv) -> None:
    benchmark = synthetic_ohlcv.copy()
    benchmark["close"] = benchmark["close"] * 1.01

    def price_loader(ticker: str, start: str | None, end: str | None):
        assert ticker == "TSLA"
        return synthetic_ohlcv

    def benchmark_loader(ticker: str, start: str | None, end: str | None):
        assert ticker == "SPY"
        return benchmark

    def openbb_loader(ticker: str):
        from tsla_research.data.openbb_loader import OpenBBSnapshot

        return OpenBBSnapshot(ticker=ticker, available=False, message="not installed")

    config = PipelineConfig.from_args(ticker="TSLA", output_dir=tmp_path)
    summary = run_pipeline(
        config,
        price_loader=price_loader,
        benchmark_loader=benchmark_loader,
        openbb_loader=openbb_loader,
        corpus_root="/opt/data/tsla_research_package",
    )

    candidate_summary = cast(dict[str, object], summary["candidate_strategies"])
    corpus_summary = cast(dict[str, object], summary["corpus_index"])

    assert cast(int, candidate_summary["allowed_count"]) >= 1
    assert cast(int, corpus_summary["paper_count"]) >= 30
    assert summary["paper_novelty_assessments"]
    assert (tmp_path / "report" / "summary.json").exists()
    assert (tmp_path / "report" / "summary.md").exists()
    assert (tmp_path / "research" / "corpus_index.json").exists()
    assert (tmp_path / "research" / "candidate_strategies.json").exists()
