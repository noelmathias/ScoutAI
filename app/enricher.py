"""The extraction pipeline: from prepared pages to finished company profiles.

For each company: build the prompt, ask the LLM, check every claim, and ask once
more about what is missing. Companies are independent. Whatever goes wrong with one
is recorded in its profile, and the others carry on.
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.candidates import Group, Person
from app.config import Settings
from app.llm import ContextLengthError, LlmError, LlmResponseError, LlmUsage, OllamaClient
from app.metrics import (
    CandidateMetrics,
    ClaimMetrics,
    CompanyMetrics,
    LlmMetrics,
    content_metrics,
)
from app.pagetext import Source
from app.prompt import Prompt, build_prompt, number_sources
from app.schemas import (
    CompanyDocument,
    CompanyProfile,
    ConfidenceBasis,
    CrawlMetadata,
    ExtractedClaims,
    ExtractedFacts,
    ProcessingStatus,
    Section,
    SectionStatus,
)
from app.utils import log_fields
from app.validator import ValidationReport, score_confidence, validate_claims

logger = logging.getLogger(__name__)

SHRINK_STEP = 0.7  # Applied to the content budget when a prompt turns out too long.
NO_CLAIMS = ExtractedClaims(
    company_overview=[], target_audience=[], contact_points=[], leadership=[]
)
NO_FACTS = ExtractedFacts(
    company_overview=None, target_audience=[], contact_points=[], leadership=[]
)


@dataclass(frozen=True, slots=True)
class CompanyResult:
    profile: CompanyProfile
    metrics: CompanyMetrics


@dataclass(slots=True)
class _Extraction:
    """The state of one company's extraction. It stays usable if a step fails."""

    document: CompanyDocument
    sources: list[Source]
    report: ValidationReport
    prompt: Prompt | None = None
    usages: list[LlmUsage] = field(default_factory=list)
    has_answer: bool = False
    error: str | None = None


async def enrich_companies(
    documents: Sequence[CompanyDocument], client: OllamaClient, settings: Settings
) -> list[CompanyResult]:
    """Extract every company's profile, in the given order.

    The client limits how many requests run at once. ``client.check`` must have
    been called before.
    """
    return await asyncio.gather(
        *(enrich_company(document, client, settings) for document in documents)
    )


async def enrich_company(
    document: CompanyDocument, client: OllamaClient, settings: Settings
) -> CompanyResult:
    """Extract one company's profile. Failures end up in the profile, and are not raised."""
    result = await _enrich(document, client, settings)
    _log_result(result)
    return result


async def _enrich(
    document: CompanyDocument, client: OllamaClient, settings: Settings
) -> CompanyResult:
    crawl = document.crawl_metadata
    if crawl.successful_pages and crawl.processing_status is ProcessingStatus.FAILED:
        # See ``app.crawler.failed_document``.
        return _failed_result(document, "Content preparation failed; the log has the reason")
    try:
        sources = number_sources(document)
        # Contact addresses are found without the LLM, so they survive its failure.
        work = _Extraction(document, sources, validate_claims(NO_CLAIMS, document, sources))
    except Exception as exc:  # One company must never end the others' extraction.
        _log_crash("validation_crashed", document, exc, settings)
        return _failed_result(document, f"Initial validation failed: {type(exc).__name__}")
    try:
        if not document.crawl_metadata.successful_pages:
            work.error = "No page of the website could be loaded"
        elif not sources:
            work.error = "The website's pages contain no readable text"
        else:
            await _extract(work, client, settings)
    except LlmError as exc:
        work.error = str(exc)
    except Exception as exc:
        _log_crash("extraction_crashed", document, exc, settings)
        work.error = f"Unexpected problem: {type(exc).__name__}"

    try:
        profile = _build_profile(work)
    except Exception as exc:
        _log_crash("profile_crashed", document, exc, settings)
        error = f"Building the profile failed: {type(exc).__name__}"
        return _failed_result(document, error, work.usages)
    try:
        metrics = _build_metrics(work)
    except Exception as exc:  # The profile is still good.
        _log_crash("metrics_crashed", document, exc, settings)
        error = f"Calculating the metrics failed: {type(exc).__name__}"
        metrics = _minimal_metrics(document, error, work.usages, succeeded=work.has_answer)
    return CompanyResult(profile, metrics)


async def _extract(work: _Extraction, client: OllamaClient, settings: Settings) -> None:
    """Ask until the overview and the audience are complete, or no attempts are left.

    Every website has these two, so not finding them means that the LLM failed. The same
    goes for a user group that the website names plainly. Leaders and contacts may be
    missing for good reason, so they are no reason to ask again. If there is a second
    request anyway, it includes the people whom the program recognised.
    """
    prompt = work.prompt = build_prompt(work.document, work.sources, settings)
    shrink = 1.0
    correction = ""
    error: LlmError | None = None
    for attempt in range(1, settings.llm_max_attempts + 1):
        logger.info(
            log_fields(
                "extraction_requested",
                url=work.document.website_url,
                attempt=attempt,
                sources=len(work.sources),
                estimated_content_tokens=prompt.selection.sent_tokens,
            )
        )
        try:
            reply = await client.ask(prompt.messages_with(correction), prompt.schema)
        except ContextLengthError as exc:
            error, shrink = exc, shrink * SHRINK_STEP
            prompt = work.prompt = build_prompt(work.document, work.sources, settings, shrink)
            continue
        work.usages.append(reply.usage)
        try:
            claims = ExtractedClaims.model_validate_json(reply.content)
        except ValidationError:
            if reply.is_complete:
                error = LlmResponseError("The LLM's answer did not have the required form")
                correction = "Your last answer was not valid. Follow the JSON format exactly."
            else:
                error = LlmResponseError("The LLM's answer was cut off at LLM_MAX_OUTPUT_TOKENS")
                correction = "Your last answer was too long. Use fewer items and short quotes."
            logger.warning(log_fields("answer_unusable", url=work.document.website_url))
            continue

        report = validate_claims(
            _without_repeats(claims, work.report.facts), work.document, work.sources
        )
        work.report = work.report.merge(report) if work.has_answer else report
        work.has_answer = True
        facts, candidates = work.report.facts, prompt.candidates
        groups, people = candidates.missing_groups(facts), candidates.missing_people(facts)
        missing = [] if facts.company_overview else ["company_overview"]
        if groups or not facts.target_audience:
            missing.append("target_audience")
        if not missing:
            return
        if people:
            missing.append("leadership")
        prompt = prompt.limited_to(missing)
        correction = _explain(missing, report, groups, people)
    if not work.has_answer:
        raise error or LlmResponseError("The LLM gave no answer")


def _without_repeats(claims: ExtractedClaims, facts: ExtractedFacts) -> ExtractedClaims:
    """Drop what an earlier answer already established.

    Otherwise, repeating a confirmed claim would improve the statistics and the score.
    """
    groups = {item.segment.lower() for item in facts.target_audience}
    people = {member.name.lower() for member in facts.leadership}
    return claims.model_copy(
        update={
            "target_audience": [
                c for c in claims.target_audience if c.segment.lower() not in groups
            ],
            "leadership": [c for c in claims.leadership if c.name.lower() not in people],
        }
    )


def _explain(
    missing: list[str], report: ValidationReport, groups: list[Group], people: list[Person]
) -> str:
    """Tell the LLM what was wrong with its last answer, and what it left out."""
    problems = [
        f'- {rejection.section}: "{rejection.claim}" was rejected: {rejection.reason}.'
        for rejection in report.rejections
        if rejection.section in missing
    ]
    left_out = [
        *(("target_audience", group.name, group.statements[0].source_id) for group in groups),
        *(("leadership", person.name, person.source_id) for person in people),
    ]
    problems += [f'- {name}: "{who}" is named in {source}.' for name, who, source in left_out]
    return "\n".join(
        [
            f"A program checked your last answer. Now fill only {' and '.join(missing)}, "
            "with quotes that are copied exactly. Do not repeat a rejected item with the same "
            "quote. Use only words of the quote for what you claim from it.",
            *problems,
        ]
    )


# --- Results -----------------------------------------------------------------


def _build_profile(work: _Extraction) -> CompanyProfile:
    facts = work.report.facts
    sections = {
        "company_overview": _section(work, "company_overview", facts.company_overview),
        "target_audience": _section(work, "target_audience", facts.target_audience),
        "contact_points": _section(work, "contact_points", facts.contact_points),
        "leadership": _section(work, "leadership", facts.leadership),
    }
    statuses = {name: section.status for name, section in sections.items()}
    crawl = work.document.crawl_metadata
    coverage = work.prompt.candidates.coverage(facts) if work.prompt else None
    score, basis = score_confidence(work.report, statuses, crawl, len(work.sources), coverage)
    return CompanyProfile(
        website_url=work.document.website_url,
        **sections,
        confidence_score=score,
        confidence_basis=basis,
        crawl_metadata=CrawlMetadata(
            processing_status=_overall_status(list(statuses.values()), crawl),
            pages_visited=crawl.pages_visited,
            successful_pages=crawl.successful_pages,
        ),
    )


def _section(work: _Extraction, name: str, data: object) -> Section:
    """Tell apart what was found, what is not on the website, and what failed."""
    if data:
        return Section(status=SectionStatus.FOUND, data=data)
    if not work.document.crawl_metadata.successful_pages:
        error = work.error
    elif name == "contact_points":
        error = None  # The program has searched the pages itself.
    elif not work.has_answer:
        error = work.error
    elif name in ("company_overview", "target_audience") and work.report.has_rejections(name):
        error = "The LLM's answer was not supported by the pages"
    else:
        error = None
    status = SectionStatus.FAILED if error else SectionStatus.NOT_FOUND
    return Section(status=status, data=data, error=error)


def _overall_status(statuses: Sequence[SectionStatus], crawl: CrawlMetadata) -> ProcessingStatus:
    failed = [status is SectionStatus.FAILED for status in statuses]
    if all(failed):
        return ProcessingStatus.FAILED
    if any(failed) or len(crawl.successful_pages) < len(crawl.pages_visited):
        return ProcessingStatus.PARTIAL
    return ProcessingStatus.COMPLETED


def _failed_result(
    document: CompanyDocument, error: str, usages: Sequence[LlmUsage] = ()
) -> CompanyResult:
    """Return a profile without any facts, for a problem in this program itself.

    It uses neither page content nor ``_build_profile``, which may be what has failed.
    """
    crawl = document.crawl_metadata
    visited, loaded = len(crawl.pages_visited), len(crawl.successful_pages)
    profile = CompanyProfile(
        website_url=document.website_url,
        company_overview=Section(status=SectionStatus.FAILED, data=None, error=error),
        target_audience=Section(status=SectionStatus.FAILED, data=[], error=error),
        contact_points=Section(status=SectionStatus.FAILED, data=[], error=error),
        leadership=Section(status=SectionStatus.FAILED, data=[], error=error),
        confidence_score=0.0,
        confidence_basis=ConfidenceBasis(
            evidence_coverage=0.0,
            validation_pass_rate=0.0,
            field_coverage=0.0,
            source_coverage=0.0,
            crawl_coverage=round(loaded / visited, 2) if visited else 0.0,
        ),
        crawl_metadata=CrawlMetadata(
            processing_status=ProcessingStatus.FAILED,
            pages_visited=crawl.pages_visited,
            successful_pages=crawl.successful_pages,
        ),
    )
    return CompanyResult(profile, _minimal_metrics(document, error, usages, succeeded=False))


def _minimal_metrics(
    document: CompanyDocument, error: str, usages: Sequence[LlmUsage], *, succeeded: bool
) -> CompanyMetrics:
    """Return what is known without the claims: what the LLM took, and what went wrong."""
    return CompanyMetrics(
        website_url=document.website_url,
        extraction_succeeded=succeeded,
        error=error,
        content=None,
        llm=LlmMetrics.of(usages),
        claims=ClaimMetrics.of(ValidationReport(NO_FACTS)),
        navigation=document.navigation,
    )


def _build_metrics(work: _Extraction) -> CompanyMetrics:
    return CompanyMetrics(
        website_url=work.document.website_url,
        extraction_succeeded=work.has_answer,
        error=work.error,
        content=content_metrics(work.prompt.selection) if work.prompt else None,
        llm=LlmMetrics.of(work.usages),
        claims=ClaimMetrics.of(work.report),
        candidates=(
            CandidateMetrics.of(work.prompt.candidates, work.report.facts) if work.prompt else None
        ),
        navigation=work.document.navigation,
    )


def _log_crash(
    event: str, document: CompanyDocument, exc: Exception, settings: Settings
) -> None:
    """Log an unexpected error by its type, because its message may quote page content."""
    logger.error(
        log_fields(event, url=document.website_url, error=type(exc).__name__),
        exc_info=exc if settings.log_level == "DEBUG" else None,
    )


def _log_result(result: CompanyResult) -> None:
    profile, metrics = result.profile, result.metrics
    logger.info(
        log_fields(
            "company_enriched",
            url=profile.website_url,
            status=profile.crawl_metadata.processing_status,
            confidence=profile.confidence_score,
            claims=metrics.claims.claims,
            rejected=metrics.claims.rejected,
            prompt_tokens=metrics.llm.prompt_tokens,
            completion_tokens=metrics.llm.completion_tokens,
            seconds=metrics.llm.total_seconds,
            error=metrics.error,
        )
    )
