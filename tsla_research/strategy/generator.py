from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from tsla_research.research.paper_corpus import CORPUS_ROOT, PaperCorpusIndex, build_corpus_index
from tsla_research.research.novelty_map import NoveltyMap

from .candidates import CandidateSet, StrategyCandidate
from .filters import filter_research_candidates, is_public_clone
from .registry import NoveltyTag


def _build_candidate(
    *,
    name: str,
    description: str,
    primitive_sources: tuple[str, ...],
    novelty_tag: NoveltyTag,
    expected_behavior: str,
    entry_rule: str,
    exit_rule: str,
    risk_controls: tuple[str, ...],
    parameter_grid: dict[str, list[object]],
    public_clone_like: bool = False,
    source_papers: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
    notes: str | None = None,
) -> StrategyCandidate:
    candidate = StrategyCandidate(
        name=name,
        description=description,
        primitive_sources=primitive_sources,
        novelty_tag=novelty_tag,
        expected_behavior=expected_behavior,
        entry_rule=entry_rule,
        exit_rule=exit_rule,
        risk_controls=risk_controls,
        parameter_grid=parameter_grid,
        public_clone_like=public_clone_like,
        source_papers=source_papers,
        tags=tags,
        notes=notes,
    )
    return replace(candidate, clone_likelihood=0.0, eligible=not is_public_clone(candidate))


def generate_candidate_strategies(corpus_root: str | Path = CORPUS_ROOT) -> CandidateSet:
    index = build_corpus_index(corpus_root)
    novelty_map = NoveltyMap(tuple(index.entries))

    specs: list[StrategyCandidate] = []

    def source_titles(*titles: str) -> tuple[str, ...]:
        return tuple(title for title in titles if title)

    specs.append(
        _build_candidate(
            name="attention_options_skew_contradiction",
            description="Trade TSLA when attention spikes disagree with the options-skew-implied direction.",
            primitive_sources=("attention", "options_skew", "short_interest"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Exploit narrative-positioning contradiction around crowded attention events.",
            entry_rule="Go long when attention is elevated, skew points higher, but narrative dispersion and positioning indicate a fade; invert for short when the opposite contradiction appears.",
            exit_rule="Exit on contradiction collapse, skew normalization, or after the event window decays.",
            risk_controls=("volatility cap", "event window only", "position size scaled by skew persistence"),
            parameter_grid={"attention_z": [1.0, 1.5, 2.0], "skew_threshold": [0.25, 0.5], "hold_days": [2, 5, 10]},
            source_papers=source_titles(
                "A Model of Investor Sentiment",
                "What Does Individual Option Volatility Smirk Tell Us About Future Equity Returns?",
                "The Information in Option Volume for Future Stock Prices",
            ),
            tags=("research_candidate", "contradiction"),
        )
    )
    specs.append(
        _build_candidate(
            name="delivery_surprise_policy_gate",
            description="Act on delivery surprises only when policy and macro context are supportive.",
            primitive_sources=("event_surprise", "policy", "regime_filter"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Reduce false positives on delivery events by requiring a favorable policy regime.",
            entry_rule="Enter long after positive delivery surprise if policy uncertainty is falling and rates/oil context is benign; enter short on downside surprises when uncertainty is rising.",
            exit_rule="Close after the event drift window or when policy regime flips.",
            risk_controls=("event-only", "macro veto", "tight stop after gap fade"),
            parameter_grid={"policy_window": [5, 10], "surprise_z": [1.0, 1.5], "macro_gate": ["benign", "neutral"]},
            source_papers=source_titles(
                "Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium?",
                "Local investor attention and post-earnings announcement drift",
                "The Causal Impact of Media in Financial Markets",
            ),
            tags=("delivery", "policy"),
        )
    )
    specs.append(
        _build_candidate(
            name="narrative_fundamental_acceleration_spread",
            description="Long when fundamentals accelerate faster than narrative; short when narrative outruns fundamentals.",
            primitive_sources=("narrative", "fundamentals", "cross_section"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Capture divergence between story intensity and underlying operating acceleration.",
            entry_rule="Compare rolling narrative acceleration to revenue/gross-margin/FCF acceleration; long the positive spread, short the negative spread.",
            exit_rule="Exit when the spread mean-reverts or when earnings/policy events invalidate the comparison.",
            risk_controls=("earnings veto", "narrative decay filter", "cap on adverse spread"),
            parameter_grid={"lookback": [10, 20, 60], "spread_threshold": [0.5, 1.0]},
            source_papers=source_titles(
                "Giving Content to Investor Sentiment: The Role of Media in the Stock Market",
                "More than Words: Quantifying Language to Measure Firms' Fundamentals",
                "Financial statement analysis and the prediction of stock returns",
            ),
            tags=("narrative", "fundamental"),
        )
    )
    specs.append(
        _build_candidate(
            name="analyst_dispersion_messageboard_contradiction",
            description="Trade when analyst dispersion and message-board sentiment disagree materially.",
            primitive_sources=("fundamentals", "attention", "cross_section"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Exploit institutional-versus-retail disagreement around TSLA revision cycles.",
            entry_rule="Go long when analyst dispersion is high, revisions are positive, and message-board sentiment remains skeptical; go short for the reverse disagreement.",
            exit_rule="Exit as revisions converge or sentiment realigns with analyst dispersion.",
            risk_controls=("revision filter", "dispersion minimum", "event blackout around earnings"),
            parameter_grid={"dispersion_q": [0.7, 0.8, 0.9], "sentiment_gap": [0.5, 1.0]},
            source_papers=source_titles(
                "Analyzing the Analysts: When Do Recommendations Add Value?",
                "Do Security Analysts Improve Their Performance with Experience?",
                "Is All That Talk Just Noise? The Information Content of Internet Stock Message Boards",
            ),
            tags=("analyst", "retail_flow"),
        )
    )
    specs.append(
        _build_candidate(
            name="short_squeeze_state_machine",
            description="Switch into squeeze mode only when short interest, call volume, and volatility all cohere.",
            primitive_sources=("volume_liquidity", "options_skew", "regime_filter"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Avoid naive squeeze chasing by requiring a controlled trend regime and persistent positioning pressure.",
            entry_rule="Enter long only when short interest rises, call volume spikes, and price gaps confirm trend continuation; otherwise stay flat.",
            exit_rule="Exit on volatility expansion beyond threshold or when squeeze signature decays.",
            risk_controls=("hard vol stop", "trend confirmation", "time-based exit"),
            parameter_grid={"short_interest_z": [1.0, 1.5], "call_volume_z": [1.0, 2.0], "max_hold": [3, 7]},
            source_papers=source_titles(
                "Short interest, institutional ownership, and stock returns",
                "The High-Volume Return Premium",
                "What Does Individual Option Volatility Smirk Tell Us About Future Equity Returns?",
            ),
            tags=("squeeze", "state_machine"),
        )
    )
    specs.append(
        _build_candidate(
            name="supply_chain_co_search_peer_lead_lag",
            description="Use ecosystem attention and peer lead-lag to anticipate TSLA reaction.",
            primitive_sources=("lead_lag", "attention", "cross_section"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Detect when suppliers or EV peers move first and TSLA lags the ecosystem shock.",
            entry_rule="Go long TSLA when supplier/peer attention rises before TSLA price confirmation; short when peers deteriorate and TSLA remains overextended.",
            exit_rule="Exit on convergence between TSLA and the ecosystem leg or when event catalysts pass.",
            risk_controls=("relative-strength filter", "event calendar alignment", "small initial size"),
            parameter_grid={"lead_window": [3, 5, 10], "relative_strength_threshold": [0.5, 1.0]},
            source_papers=source_titles(
                "In Search of Attention",
                "The Attention Hypothesis and Stock Return Predictability",
                "Media Coverage and the Cross-section of Stock Returns",
            ),
            tags=("supply_chain", "ecosystem"),
        )
    )
    specs.append(
        _build_candidate(
            name="policy_elasticity_regime_switcher",
            description="Switch sleeves based on whether TSLA behaves like a policy-sensitive growth asset or a cash-flow name.",
            primitive_sources=("policy", "momentum", "regime_filter"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Allocate to trend, mean reversion, or flat depending on macro and policy elasticity.",
            entry_rule="Use policy, rates, and energy context to choose the active sleeve; enable momentum only when policy elasticity is high and volatility is contained.",
            exit_rule="Switch sleeves when the regime classifier flips or when event risk is elevated.",
            risk_controls=("regime confirmation", "cross-asset veto", "flat default"),
            parameter_grid={"policy_state": ["supportive", "neutral", "hostile"], "regime_lookback": [20, 60]},
            source_papers=source_titles(
                "A Five-Factor Asset Pricing Model",
                "Betting Against Beta",
                "Liquidity Risk and Expected Stock Returns",
            ),
            tags=("regime", "policy"),
        )
    )
    specs.append(
        _build_candidate(
            name="event_driven_contrarian_drift",
            description="Fade overreaction when attention decays faster than fundamentals and derivatives pricing.",
            primitive_sources=("event_surprise", "attention", "options_skew"),
            novelty_tag=NoveltyTag.NOVEL_COMBINATION,
            expected_behavior="Capture post-event mean reversion only when the narrative loses heat quickly.",
            entry_rule="Enter contrarian positions after events when attention decays faster than surprise persistence and option pricing stops confirming the move.",
            exit_rule="Exit on drift exhaustion or renewed attention spike.",
            risk_controls=("event-veto around earnings", "attention half-life filter", "gap-risk cap"),
            parameter_grid={"attention_decay": [2, 3, 5], "drift_window": [2, 5, 10]},
            source_papers=source_titles(
                "Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium?",
                "Limited Attention, Information Disclosure, and Financial Reporting",
                "The Sum of All FEARS Investor Sentiment and Asset Prices",
            ),
            tags=("drift", "contrarian"),
        )
    )
    specs.append(
        _build_candidate(
            name="innovation_durability_filter",
            description="Permit longs only when innovation durability can support a premium valuation regime.",
            primitive_sources=("innovation", "fundamentals", "regime_filter"),
            novelty_tag=NoveltyTag.NICHE,
            expected_behavior="Filter long exposure by innovation persistence and margin durability.",
            entry_rule="Go long only when innovation proxies, gross-margin durability, and product-cycle timing all remain constructive.",
            exit_rule="Exit when innovation proxies weaken or margin durability deteriorates.",
            risk_controls=("valuation cap", "innovation decay stop", "earnings confirmation"),
            parameter_grid={"innovation_q": [0.6, 0.8], "margin_floor": [0.05, 0.1]},
            source_papers=source_titles(
                "Asset Growth and the Cross-Section of Stock Returns",
                "Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers",
            ),
            tags=("filter", "innovation"),
        )
    )

    # A baseline clone-like example is kept for rejection visibility only.
    specs.append(
        _build_candidate(
            name="moving_average_crossover_clone",
            description="Plain moving-average crossover that resembles a common public strategy.",
            primitive_sources=("momentum", "regime_filter"),
            novelty_tag=NoveltyTag.COMMON,
            expected_behavior="Baseline trend following only.",
            entry_rule="Go long on golden cross and short on death cross.",
            exit_rule="Exit on opposite cross.",
            risk_controls=("none beyond simple stops",),
            parameter_grid={"fast_window": [10, 20], "slow_window": [50, 100]},
            public_clone_like=True,
            tags=("baseline", "rejected"),
        )
    )

    # Use the novelty map to annotate clone likelihoods and eligibility.
    assessed = []
    for candidate in specs:
        assessment = novelty_map.assess_text(candidate.name, candidate.description, candidate.primitive_sources)
        assessed.append(
            replace(
                candidate,
                clone_likelihood=assessment.clone_likelihood,
                eligible=assessment.eligible and candidate.eligible,
                metadata={
                    **candidate.metadata,
                    "novelty_verdict": assessment.verdict,
                    "matched_patterns": list(assessment.matched_patterns),
                    "rationale": assessment.rationale,
                },
            )
        )

    allowed, rejected = filter_research_candidates(assessed)
    return CandidateSet(allowed=allowed, rejected=rejected)


def build_candidate_artifacts(candidates: CandidateSet, *, corpus_index: PaperCorpusIndex | None = None) -> dict[str, object]:
    payload = candidates.to_dict()
    if corpus_index is not None:
        payload["corpus_summary"] = {
            "paper_count": len(corpus_index.entries),
            "novelty_summary": corpus_index.novelty_summary(),
            "primitive_summary": corpus_index.primitive_summary(),
        }
    return payload


def build_candidate_markdown(candidates: CandidateSet, *, corpus_index: PaperCorpusIndex | None = None) -> str:
    lines = ["# TSLA Candidate Strategy Index", "", "## Summary"]
    lines.append(f"- Allowed candidates: {len(candidates.allowed)}")
    lines.append(f"- Rejected candidates: {len(candidates.rejected)}")
    if corpus_index is not None:
        lines.append(f"- Corpus papers: {len(corpus_index.entries)}")
    lines.append("")
    for heading, items in (("Allowed", candidates.allowed), ("Rejected", candidates.rejected)):
        lines.append(f"## {heading}")
        for candidate in items:
            lines.append(f"### {candidate.name}")
            lines.append(f"- Novelty: {candidate.novelty_tag.value}")
            lines.append(f"- Eligible: {candidate.eligible}")
            lines.append(f"- Clone likelihood: {candidate.clone_likelihood}")
            lines.append(f"- Primitive sources: {', '.join(candidate.primitive_sources)}")
            lines.append(f"- Expected behavior: {candidate.expected_behavior}")
            lines.append(f"- Entry rule: {candidate.entry_rule}")
            lines.append(f"- Exit rule: {candidate.exit_rule}")
            lines.append(f"- Risk controls: {', '.join(candidate.risk_controls)}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_candidate_artifacts(
    output_dir: str | Path,
    candidates: CandidateSet,
    *,
    corpus_index: PaperCorpusIndex | None = None,
    filename_prefix: str = "candidate_strategies",
) -> dict[str, Path]:
    output_path = Path(output_dir)
    research_dir = output_path / "research"
    research_dir.mkdir(parents=True, exist_ok=True)
    json_path = research_dir / f"{filename_prefix}.json"
    md_path = research_dir / f"{filename_prefix}.md"
    payload = build_candidate_artifacts(candidates, corpus_index=corpus_index)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    md_path.write_text(build_candidate_markdown(candidates, corpus_index=corpus_index))
    return {"json": json_path, "markdown": md_path}
