"""The extraction pipeline: from prepared pages to finished company profiles.

For each company: build the prompt, ask the LLM, check every claim, and ask once
more about what is missing. Companies are independent. Whatever goes wrong with one
is recorded in its profile, and the others carry on.

Pages that only a search has found are not part of these requests. If they name leaders
whom the profile lacks, a request of its own asks about them. A search can therefore add
leaders, but not change what is found on the website's other pages. The same goes for pages
that a website has for single groups of customers: each gets a request, and can only add the
group that it is for.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.candidates import Candidates, Group, Person, find_leaders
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
from app.prompt import (
    NO_GROUP,
    NOT_A_LEADER,
    Prompt,
    build_audience_prompt,
    build_leader_prompt,
    build_prompt,
    number_sources,
)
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
from app.segments import tidy_name
from app.urls import brand_pattern, site_domain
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


_BETTER_OVERVIEW = (
    "A program checked your last answer. {problem} Now fill only company_overview, with quotes "
    "that are copied exactly. Let the second sentence name what customers get from the product "
    "or do with it, and quote a passage that says so."
)


@dataclass(frozen=True, slots=True)
class CompanyResult:
    profile: CompanyProfile
    metrics: CompanyMetrics


@dataclass(slots=True)
class _Extraction:
    """The state of one company's extraction. It stays usable if a step fails."""

    document: CompanyDocument
    sources: list[Source]  # The website's own pages.
    found_sources: list[Source]  # Those that only a search has found.
    audience_sources: list[Source]  # Those that may be for one group of customers each.
    report: ValidationReport
    prompt: Prompt | None = None
    candidates: Candidates = field(default_factory=Candidates)
    usages: list[LlmUsage] = field(default_factory=list)
    has_answer: bool = False
    error: str | None = None


async def enrich_companies(
    documents: Sequence[CompanyDocument],
    client: OllamaClient,
    settings: Settings,
    on_result: Callable[[CompanyResult], None] = lambda _: None,
) -> list[CompanyResult]:
    """Extract every company's profile, in the given order.

    ``on_result`` is called with each result as soon as it is there. The client limits how
    many requests run at once. ``client.check`` must have been called before.
    """

    async def enrich(document: CompanyDocument) -> CompanyResult:
        result = await enrich_company(document, client, settings)
        on_result(result)
        return result

    return await asyncio.gather(*map(enrich, documents))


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
        numbered = number_sources(document)
        sources = [source for source in numbered if not source.page.is_extra]
        found = [source for source in numbered if source.page.found_by_search]
        audience = [source for source in numbered if source.page.for_audience]
        # Contact addresses are found without the LLM, so they survive its failure.
        report = validate_claims(NO_CLAIMS, document, sources)
        work = _Extraction(document, sources, found, audience, report)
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
            await _improve_overview(work, client, settings)
            await _extract_found_leaders(work, client, settings)
            await _extract_audiences(work, client, settings)
    except LlmError as exc:
        work.error = str(exc)
    except Exception as exc:
        _log_crash("extraction_crashed", document, exc, settings)
        work.error = f"Unexpected problem: {type(exc).__name__}"

    try:
        if not work.report.facts.company_overview:
            work.report = work.report.with_spare_sentences()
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
    website = _without_extra_pages(work.document)
    prompt = work.prompt = build_prompt(website, work.sources, settings)
    work.candidates = prompt.candidates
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
            prompt = work.prompt = build_prompt(website, work.sources, settings, shrink)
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
        error = None  # Of an earlier request, which this answer makes up for.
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
    if error:  # What the earlier answers have found stays.
        work.error = str(error)


async def _improve_overview(
    work: _Extraction, client: OllamaClient, settings: Settings
) -> None:
    """Ask once more if the second overview sentence repeats the first one, or is doubtful.

    The overview stays unless the new answer gives a better one, and whatever goes wrong here
    has no effect on the profile.
    """
    url = work.document.website_url
    problem = work.report.overview_problem
    if problem is None or work.prompt is None or settings.llm_max_attempts < 2:
        return
    logger.info(log_fields("overview_requested_again", url=url, reason=problem))
    prompt = work.prompt.limited_to(["company_overview"])
    try:
        correction = _BETTER_OVERVIEW.format(problem=problem)
        reply = await client.ask(prompt.messages_with(correction), prompt.schema)
        work.usages.append(reply.usage)
        claims = ExtractedClaims.model_validate_json(reply.content)
    except (LlmError, ValidationError) as exc:
        logger.warning(log_fields("overview_kept", url=url, reason=type(exc).__name__))
        return
    overview = NO_CLAIMS.model_copy(update={"company_overview": claims.company_overview})
    report = work.report.merge(validate_claims(overview, work.document, work.sources))
    if report.overview_problem:
        logger.info(log_fields("overview_kept", url=url, reason="the new answer is no better"))
        return
    work.report = report


def _without_extra_pages(document: CompanyDocument) -> CompanyDocument:
    """Return the document as it would be without the pages that get requests of their own."""
    extra = {page.source_url for page in document.pages if page.is_extra}
    profiles = [m for m in document.linkedin_profiles if m.source_url not in extra]
    pages = [page for page in document.pages if page.source_url not in extra]
    return document.model_copy(update={"pages": pages, "linkedin_profiles": profiles})


async def _extract_found_leaders(
    work: _Extraction, client: OllamaClient, settings: Settings
) -> None:
    """Ask once about the leaders whom only pages found by a search name.

    They are an extra. If the request fails, the profile stays as it is, and its candidates
    show who is missing.
    """
    brand = brand_pattern(site_domain(str(work.document.website_url)))
    found = Candidates(people=tuple(find_leaders(work.found_sources, brand)))
    people = found.missing_people(work.report.facts)
    if not people:
        return
    known = {person.name for person in work.candidates.people}
    work.candidates = Candidates(
        people=(*work.candidates.people, *(p for p in people if p.name not in known)),
        groups=work.candidates.groups,
    )
    url = work.document.website_url
    logger.info(log_fields("found_leaders_requested", url=url, people=len(people)))
    prompt = build_leader_prompt(work.document, work.found_sources, people, settings)
    try:
        reply = await client.ask(prompt.messages_with(), prompt.schema)
        work.usages.append(reply.usage)
        claims = ExtractedClaims.model_validate_json(reply.content)
    except (LlmError, ValidationError) as exc:
        logger.warning(log_fields("found_leaders_failed", url=url, error=type(exc).__name__))
        return
    confirmed = [claim for claim in claims.leadership if claim.role != NOT_A_LEADER]
    leaders = NO_CLAIMS.model_copy(update={"leadership": confirmed})
    sources = [*work.sources, *work.found_sources]
    work.report = work.report.merge(validate_claims(leaders, work.document, sources))


async def _extract_audiences(
    work: _Extraction, client: OllamaClient, settings: Settings
) -> None:
    """Ask about each page that may be for one group of customers, one page at a time.

    A page can therefore not influence what is found on another one. These pages are an
    extra: if a request fails, the profile stays as it is.
    """
    url = work.document.website_url
    for source in work.audience_sources:
        prompt = build_audience_prompt(work.document, source, settings)
        if prompt is None:
            continue
        page_url = source.page.source_url
        logger.info(log_fields("audience_requested", url=url, page=page_url))
        try:
            reply = await client.ask(prompt.messages_with(), prompt.schema)
            work.usages.append(reply.usage)
            claims = ExtractedClaims.model_validate_json(reply.content)
        except (LlmError, ValidationError) as exc:
            logger.warning(
                log_fields("audience_failed", url=url, page=page_url, error=type(exc).__name__)
            )
            if isinstance(exc, LlmError) and not isinstance(exc, LlmResponseError):
                return  # The server has a problem, so the other requests would fail as well.
            continue
        named = [c for c in claims.target_audience if c.segment.strip(" .").lower() != NO_GROUP]
        groups = NO_CLAIMS.model_copy(update={"target_audience": named})
        work.report = work.report.merge(validate_claims(groups, work.document, [source]))


def _without_repeats(claims: ExtractedClaims, facts: ExtractedFacts) -> ExtractedClaims:
    """Drop what an earlier answer already established.

    A repeated claim adds nothing, and a mistake in it does not make the first one wrong.
    """
    groups = {item.segment.lower() for item in facts.target_audience}
    people = {member.name.lower() for member in facts.leadership}
    return claims.model_copy(
        update={
            "target_audience": [
                claim
                for claim in claims.target_audience
                if tidy_name(claim.segment).lower() not in groups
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
    readable_pages = len(work.sources) + len(work.found_sources)
    coverage = work.candidates.coverage(facts)
    score, basis = score_confidence(work.report, statuses, crawl, readable_pages, coverage)
    return CompanyProfile(
        website_url=work.document.website_url,
        **sections,
        confidence_score=score,
        confidence_basis=basis,
        crawl_metadata=CrawlMetadata(
            processing_status=_overall_status(list(statuses.values()), crawl),
            pages_visited=crawl.pages_visited,
            successful_pages=crawl.successful_pages,
            optional_pages=crawl.optional_pages,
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
    elif name in ("company_overview", "target_audience"):
        # Every website has these. An empty answer does not prove the opposite, because the
        # LLM may have overlooked them, and a second request does not allow it.
        if work.report.has_rejections(name):
            error = "The LLM's answer was not supported by the pages"
        else:
            error = work.error or "The LLM gave no answer for this section"
    else:
        error = None
    status = SectionStatus.FAILED if error else SectionStatus.NOT_FOUND
    return Section(status=status, data=data, error=error)


def _overall_status(statuses: Sequence[SectionStatus], crawl: CrawlMetadata) -> ProcessingStatus:
    failed = [status is SectionStatus.FAILED for status in statuses]
    if all(failed):
        return ProcessingStatus.FAILED
    loaded, required = crawl.required_pages
    if any(failed) or loaded < required:
        return ProcessingStatus.PARTIAL
    return ProcessingStatus.COMPLETED


def _failed_result(
    document: CompanyDocument, error: str, usages: Sequence[LlmUsage] = ()
) -> CompanyResult:
    """Return a profile without any facts, for a problem in this program itself.

    It uses neither page content nor ``_build_profile``, which may be what has failed.
    """
    crawl = document.crawl_metadata
    loaded, required = crawl.required_pages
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
            crawl_coverage=round(loaded / required, 2) if required else 0.0,
        ),
        crawl_metadata=CrawlMetadata(
            processing_status=ProcessingStatus.FAILED,
            pages_visited=crawl.pages_visited,
            successful_pages=crawl.successful_pages,
            optional_pages=crawl.optional_pages,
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
            CandidateMetrics.of(work.candidates, work.report.facts) if work.prompt else None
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
