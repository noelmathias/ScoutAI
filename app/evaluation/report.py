"""The evaluation report: all results of an evaluation as data.

A report depends on nothing but its inputs. It has no times and no paths, so the same
inputs always give the same report, on every computer.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Literal

from pydantic import Field

from app.evaluation.confidence import CompanyConfidence, ConfidenceReport, assess_confidence
from app.evaluation.dataset import FactCategory, GoldDataset, VerificationStatus
from app.evaluation.evidence import (
    EvidenceCounts,
    EvidenceMetrics,
    EvidenceProblem,
    check_evidence,
)
from app.evaluation.matching import (
    CompanyMatch,
    MissedFact,
    MissReason,
    Statement,
    Verdict,
    match_company,
)
from app.evaluation.predictions import fingerprint
from app.evaluation.scoring import (
    MacroScores,
    Scores,
    count_fields,
    total,
    total_fields,
    weak_fields,
)
from app.evaluation.sources import Sources
from app.schemas import CompanyProfile, ProcessingStatus, Score, StrictModel

NOT_AUDITED = (
    "The reference facts were selected and checked with the help of an AI model that knew "
    "ScoutAI's results. No person has audited them independently, so they can have mistakes."
)
NOTES = (
    "Recall is the share of the benchmark's facts that was found. The benchmark is a "
    "selection, so recall does not say how much of a whole website was found.",
    "An incorrect statement repeats another one, or is not in the benchmark. If its "
    "evidence holds up, it can still be true; the benchmark then has a gap.",
)


class BenchmarkInfo(StrictModel):
    version: str
    captured_on: date
    companies: int
    human_audited: bool = Field(description="A person has checked the facts independently.")
    method: str = Field(description="How the facts were selected and checked.")
    scored_facts: int = Field(description="With the status 'verified'. Only these are scored.")
    pending_facts: int
    unavailable_facts: int
    scope: str


class Fingerprints(StrictModel):
    """SHA-256 of each input's content. The formatting of the files makes no difference."""

    gold_dataset: str
    predictions: str
    captured_pages: str


class CompanyReport(StrictModel):
    """The results for one company of the benchmark."""

    company: str
    processing_status: ProcessingStatus | None = Field(description="Null without a profile.")
    confidence: Score | None = Field(description="Null without a profile.")
    scores: Scores
    fields: dict[FactCategory, Scores]
    weak_fields: list[FactCategory] = Field(
        description="Fields with a lower F1 than the company as a whole, the weakest first."
    )
    missed_by_reason: dict[MissReason, int]
    evidence: EvidenceMetrics | None = Field(description="Null without a profile.")


class Findings(StrictModel):
    """Every single result, so that all scores can be checked by hand."""

    correct: list[Statement]
    incorrect: list[Statement]
    not_scored: list[Statement]
    missed: list[MissedFact]
    rightly_left_out: list[str] = Field(description="IDs of facts known to be unavailable.")
    evidence_problems: list[EvidenceProblem]


class EvaluationReport(StrictModel):
    schema_version: Literal[1] = 1
    benchmark: BenchmarkInfo
    fingerprints: Fingerprints
    companies_not_in_benchmark: list[str] = Field(description="Profiles that were not evaluated.")
    micro: Scores = Field(description="Over all facts; every fact has the same weight.")
    macro_by_company: MacroScores
    macro_by_field: MacroScores
    fields: dict[FactCategory, Scores]
    weak_fields: list[FactCategory] = Field(
        description="Fields with a lower F1 than all fields together, the weakest first."
    )
    missed_by_reason: dict[MissReason, int]
    companies: list[CompanyReport]
    evidence: EvidenceMetrics
    confidence: ConfidenceReport
    findings: Findings
    notes: list[str]


def evaluate(
    dataset: GoldDataset,
    profiles: Mapping[str, CompanyProfile],
    sources: Sources,
    rejected_claims: Mapping[str, int] | None = None,
    notes: Sequence[str] = (),
) -> EvaluationReport:
    """Compare profiles with the gold dataset.

    Args:
        dataset: The benchmark. All of its companies are evaluated; without a profile, all
            facts about a company are missed.
        profiles: By domain. Profiles of other companies are only listed.
        sources: What was found on the official pages.
        rejected_claims: What the extraction itself has rejected, by domain, if known.
        notes: Remarks about the inputs, to be added to the report.
    """
    matches, evidence, problems = [], {}, []
    for company in dataset.companies:
        facts, profile = dataset.facts_of(company.domain), profiles.get(company.domain)
        matches.append(match_company(company, facts, profile, sources))
        if profile:
            evidence[company.domain], found = check_evidence(profile, company, facts, sources)
            problems += found
    counts = {match.company: count_fields(match) for match in matches}
    fields = total_fields(counts.values())
    rejected = {domain: (rejected_claims or {}).get(domain) for domain in evidence}
    companies = [
        _company_report(match, profiles.get(match.company), evidence, rejected)
        for match in matches
    ]
    return EvaluationReport(
        benchmark=_benchmark_info(dataset),
        fingerprints=Fingerprints(
            gold_dataset=fingerprint([dataset]),
            predictions=fingerprint(profiles.values()),
            captured_pages=fingerprint(sources.pages()),
        ),
        companies_not_in_benchmark=sorted(set(profiles) - set(counts)),
        micro=Scores.of(total(fields.values())),
        macro_by_company=MacroScores.of(total(own.values()) for own in counts.values()),
        macro_by_field=MacroScores.of(fields.values()),
        fields={field: Scores.of(own) for field, own in fields.items()},
        weak_fields=weak_fields(fields),
        missed_by_reason=_count_reasons(fact for match in matches for fact in match.missed),
        companies=companies,
        evidence=sum(evidence.values(), EvidenceCounts()).metrics(_add_known(rejected.values())),
        confidence=assess_confidence(
            [
                CompanyConfidence.of(item.company, item.confidence, item.scores)
                for item in companies
                if item.confidence is not None
            ]
        ),
        findings=_findings(matches, problems),
        notes=[*([] if dataset.human_audited else [NOT_AUDITED]), *NOTES, *notes],
    )


def _benchmark_info(dataset: GoldDataset) -> BenchmarkInfo:
    return BenchmarkInfo(
        version=dataset.version,
        captured_on=dataset.captured_on,
        companies=len(dataset.companies),
        human_audited=dataset.human_audited,
        method=dataset.method,
        scored_facts=dataset.count(VerificationStatus.VERIFIED),
        pending_facts=dataset.count(VerificationStatus.PENDING),
        unavailable_facts=dataset.count(VerificationStatus.UNAVAILABLE),
        scope=dataset.scope,
    )


def _company_report(
    match: CompanyMatch,
    profile: CompanyProfile | None,
    evidence: Mapping[str, EvidenceCounts],
    rejected: Mapping[str, int | None],
) -> CompanyReport:
    fields = count_fields(match)
    return CompanyReport(
        company=match.company,
        processing_status=profile.crawl_metadata.processing_status if profile else None,
        confidence=profile.confidence_score if profile else None,
        scores=Scores.of(total(fields.values())),
        fields={field: Scores.of(counts) for field, counts in fields.items()},
        weak_fields=weak_fields(fields),
        missed_by_reason=_count_reasons(match.missed),
        evidence=evidence[match.company].metrics(rejected[match.company]) if profile else None,
    )


def _count_reasons(missed: Iterable[MissedFact]) -> dict[MissReason, int]:
    counts = Counter(fact.reason for fact in missed)
    return {reason: counts[reason] for reason in MissReason if counts[reason]}


def _findings(matches: Iterable[CompanyMatch], problems: list[EvidenceProblem]) -> Findings:
    matches = list(matches)
    statements = [statement for match in matches for statement in match.statements]
    by_verdict = {
        verdict: [statement for statement in statements if statement.verdict is verdict]
        for verdict in Verdict
    }
    return Findings(
        correct=by_verdict[Verdict.CORRECT],
        incorrect=by_verdict[Verdict.INCORRECT],
        not_scored=by_verdict[Verdict.NOT_SCORED],
        missed=[fact for match in matches for fact in match.missed],
        rightly_left_out=[fact_id for match in matches for fact_id in match.abstentions],
        evidence_problems=problems,
    )


def _add_known(numbers: Iterable[int | None]) -> int | None:
    """Add up the numbers, unless one is unknown. The sum would be too low."""
    numbers = list(numbers)
    known = [number for number in numbers if number is not None]
    return sum(known) if known and len(known) == len(numbers) else None
