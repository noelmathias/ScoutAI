"""Run metrics: what the LLM calls took, and how well the answers held up.

Written to ``output/metrics.json``, next to the results. Times and exact token
counts come from the Ollama server; token counts marked as estimated are made
before the request, without a tokenizer.
"""

from collections.abc import Sequence
from dataclasses import asdict
from typing import Self

from pydantic import Field, HttpUrl

from app.candidates import Candidates
from app.llm import LlmUsage
from app.prompt import ContentSelection
from app.schemas import ExtractedFacts, NavigationLog, ProfileRecord, Score, StrictModel
from app.validator import ValidationReport

COST_NOTE = (
    "The model runs locally, so nothing is paid to an API provider. Running it is not free: "
    "its electricity and hardware costs are not calculated."
)
SEARCH_COST_NOTE = (
    "The model runs locally; its electricity and hardware costs are not calculated. The Google "
    "searches went through SerpApi. What they cost depends on the plan, so it is not known here."
)


class LlmMetrics(StrictModel):
    """Totals over the answers received. Requests that failed have no measurements."""

    answers: int = 0
    prompt_tokens: int = Field(default=0, description="Counted by the server.")
    completion_tokens: int = Field(default=0, description="Counted by the server.")
    load_seconds: float = Field(default=0, description="Loading the model into memory.")
    prompt_seconds: float = Field(default=0, description="Reading the prompt.")
    generation_seconds: float = Field(default=0, description="Writing the answer.")
    total_seconds: float = 0

    @classmethod
    def of(cls, usages: Sequence[LlmUsage]) -> Self:
        totals = {
            name: round(sum(getattr(usage, name) for usage in usages), 2)
            for name in LlmUsage.__dataclass_fields__
        }
        return cls(answers=len(usages), **totals)

    def __add__(self, other: Self) -> Self:
        mine, theirs = self.model_dump(), other.model_dump()
        return type(self)(**{name: round(mine[name] + theirs[name], 2) for name in mine})


class ContentMetrics(StrictModel):
    """How much of the prepared page text was sent. Token counts are estimates."""

    available_tokens: int = Field(description="In the prepared documents.")
    budget_tokens: int
    sent_tokens: int
    sent_chars: int
    passages: int
    passages_sent: int
    repeated_blocks: int = Field(description="Left out as part of another passage.")
    withheld_blocks: int = Field(description="Left out for addressing an AI.")
    important_left_out: int = Field(
        description="Passages over the budget that may name people or contacts."
    )


class RejectedClaim(StrictModel):
    section: str
    claim: str
    reason: str


class ClaimMetrics(StrictModel):
    """What became of the LLM's claims."""

    claims: int
    supported: int
    rejected: int
    rejected_optional: int = Field(
        default=0,
        exclude_if=lambda count: not count,
        description="Those of the rejected ones that are about optional pages. They do not "
        "lower the profile's validation_pass_rate.",
    )
    quotations_verified: int = Field(description="Found word for word on the cited page.")
    sources_corrected: int = Field(description="Found word for word, but on another page.")
    evidence_verification_rate: Score | None = Field(
        description="Share of quotations found on the cited page; null without claims."
    )
    added_by_program: int = Field(description="Email addresses that the LLM left out.")
    linkedin_profiles: list[ProfileRecord] = Field(
        default_factory=list,
        description="Where each LinkedIn profile in the output comes from.",
    )
    rejections: list[RejectedClaim]

    @classmethod
    def of(cls, report: ValidationReport) -> Self:
        return cls(
            claims=report.claims,
            supported=report.claims_supported,
            rejected=report.claims - report.claims_supported,
            rejected_optional=report.rejected_optional,
            quotations_verified=report.quotations_verified,
            sources_corrected=report.sources_corrected,
            evidence_verification_rate=_rate(report.quotations_verified, report.claims),
            added_by_program=report.added_by_program,
            linkedin_profiles=report.profiles,
            rejections=[RejectedClaim(**asdict(rejection)) for rejection in report.rejections],
        )


class CandidateMetrics(StrictModel):
    """People and user groups that the program recognised without the LLM."""

    people: int
    groups: int
    coverage: Score | None = Field(description="Share in the profile; null without any.")
    left_out: list[str] = Field(description="Recognised, but not in the profile.")

    @classmethod
    def of(cls, candidates: Candidates, facts: ExtractedFacts) -> Self:
        people, groups = candidates.missing_people(facts), candidates.missing_groups(facts)
        return cls(
            people=len(candidates.people),
            groups=len(candidates.groups),
            coverage=candidates.coverage(facts),
            left_out=[
                *(f"leadership: {person.name}, {person.role}" for person in people),
                *(f"target_audience: {group.name}" for group in groups),
            ],
        )


class CompanyMetrics(StrictModel):
    website_url: HttpUrl
    extraction_succeeded: bool = Field(description="The LLM gave a usable answer.")
    error: str | None
    content: ContentMetrics | None = Field(description="Null if nothing was sent.")
    llm: LlmMetrics
    claims: ClaimMetrics
    candidates: CandidateMetrics | None = Field(
        default=None, description="Null if nothing was sent."
    )
    navigation: NavigationLog | None = Field(
        default=None, description="What the crawler did, and why. Null if it is not known."
    )


class RunTotals(StrictModel):
    companies: int
    extractions_succeeded: int
    extractions_failed: int
    claims: int
    claims_supported: int
    claims_rejected: int
    evidence_verification_rate: Score | None
    searches: int = Field(description="Google searches, including failed ones.")
    llm: LlmMetrics


class RunMetrics(StrictModel):
    llm_model: str
    wall_seconds: float = Field(description="The whole run, including crawling.")
    external_api_cost_usd: float | None = Field(description="Null if it is not known.")
    cost_note: str
    totals: RunTotals
    companies: list[CompanyMetrics]


def content_metrics(selection: ContentSelection) -> ContentMetrics:
    return ContentMetrics(**asdict(selection))


def summarise_run(
    companies: Sequence[CompanyMetrics], llm_model: str, wall_seconds: float
) -> RunMetrics:
    """Add up the companies' metrics."""
    claims = [company.claims for company in companies]
    total = sum(item.claims for item in claims)
    succeeded = sum(company.extraction_succeeded for company in companies)
    searches = sum(company.navigation.searches for company in companies if company.navigation)
    return RunMetrics(
        llm_model=llm_model,
        wall_seconds=round(wall_seconds, 1),
        external_api_cost_usd=None if searches else 0.0,
        cost_note=SEARCH_COST_NOTE if searches else COST_NOTE,
        totals=RunTotals(
            companies=len(companies),
            extractions_succeeded=succeeded,
            extractions_failed=len(companies) - succeeded,
            claims=total,
            claims_supported=sum(item.supported for item in claims),
            claims_rejected=sum(item.rejected for item in claims),
            evidence_verification_rate=_rate(sum(c.quotations_verified for c in claims), total),
            searches=searches,
            llm=sum((company.llm for company in companies), LlmMetrics()),
        ),
        companies=list(companies),
    )


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None
