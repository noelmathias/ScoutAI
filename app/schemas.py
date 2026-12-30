"""Pydantic models for the data passed between stages and written to output.

There are five top-level models, one per stage:

* ``CrawlResult`` is what the crawler returns: every page and how loading it went.
* ``CompanyDocument`` is the cleaned text of those pages, ready for the LLM.
* ``ExtractedClaims`` is all the LLM may return. Nothing in it is trusted. It has no
  status or confidence fields, so the model cannot grade its own work.
* ``ExtractedFacts`` holds the claims that were confirmed against the pages.
* ``CompanyProfile`` is the final output. The pipeline builds it from those facts
  and adds the section statuses, confidence score and crawl metadata.
"""

import re
from enum import StrEnum
from typing import Annotated, Any, Generic, Self, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    HttpUrl,
    computed_field,
    model_validator,
)

# --- Field types -------------------------------------------------------------

_PLACEHOLDERS = frozenset(
    {"-", "n/a", "na", "none", "null", "unknown"}
    | {"not available", "not found", "not provided", "not specified"}
)
_ABBREVIATIONS = frozenset(
    {"co.", "corp.", "inc.", "ltd.", "dr.", "mr.", "mrs.", "ms.", "no.", "st.", "vs."}
)
_INITIALS = re.compile(r"(?:[A-Za-z]\.)+")


def _reject_placeholder(value: str) -> str:
    """Reject filler such as "N/A", which would look like a real value."""
    if value.lower().rstrip(".") in _PLACEHOLDERS:
        raise ValueError("placeholder text is not a value; use null or an empty list")
    return value


def _require_two_sentences(value: str) -> str:
    """Reject text that cannot be read as exactly two sentences.

    A full stop after an abbreviation, or before a lower-case word, may or may
    not end a sentence. Such cases are counted both ways and get the benefit of
    the doubt.
    """
    certain = possible = 1
    words = value.split()
    for word, following in zip(words, words[1:]):
        word = word.strip("\"'“”‘’()[]")
        if not word.endswith((".", "!", "?")):
            continue
        possible += 1
        ambiguous = (
            following[0].islower()
            or word.lower() in _ABBREVIATIONS
            or _INITIALS.fullmatch(word)
        )
        if not ambiguous:
            certain += 1
    if not certain <= 2 <= possible:
        raise ValueError("summary must be exactly two sentences")
    return value


def _canonical_linkedin_profile(url: HttpUrl) -> HttpUrl:
    """Accept personal LinkedIn profiles only, reduced to their canonical URL."""
    host = url.host or ""
    parts = [part for part in (url.path or "").split("/") if part]
    is_linkedin = host == "linkedin.com" or host.endswith(".linkedin.com")
    if not is_linkedin or len(parts) < 2 or parts[0].lower() != "in":
        raise ValueError("expected a profile URL like https://www.linkedin.com/in/name")
    return HttpUrl(f"https://www.linkedin.com/in/{parts[1]}")


Text = Annotated[
    str, Field(min_length=1, max_length=500), AfterValidator(_reject_placeholder)
]
TwoSentenceSummary = Annotated[Text, AfterValidator(_require_two_sentences)]
LinkedInProfileUrl = Annotated[HttpUrl, AfterValidator(_canonical_linkedin_profile)]
Score = Annotated[float, Field(strict=True, ge=0.0, le=1.0)]


class StrictModel(BaseModel):
    """Base for all models: read-only, and unknown fields are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


_unset = {"default": None, "exclude_if": lambda value: value is None}
_false = {"default": False, "exclude_if": lambda value: not value}
_none_listed = {"default_factory": list, "exclude_if": lambda value: not value}


# --- Navigation --------------------------------------------------------------


class InformationNeed(StrEnum):
    """What the crawler looks for. The first four are the sections of a profile.

    A need is missing while less was found than ``app.gaps`` asks for, which can be some.
    """

    COMPANY_OVERVIEW = "company_overview"
    TARGET_AUDIENCE = "target_audience"
    CONTACT_POINTS = "contact_points"
    LEADERSHIP = "leadership"
    LINKEDIN_PROFILES = "linkedin_profiles"  # Of the leaders found so far.


class SearchSource(StrEnum):
    """What kind of page a search result leads to."""

    COMPANY_WEBSITE = "company_website"
    LINKEDIN_PROFILE = "linkedin_profile"
    OTHER = "other"


class SearchResult(StrictModel):
    """One result of a Google search. It is a lead, never evidence for a fact."""

    title: str
    url: HttpUrl
    snippet: str
    source_type: SearchSource
    query: str


class ProfileOrigin(StrEnum):
    """Where a LinkedIn profile in the output comes from."""

    COMPANY_WEBSITE = "company_website"
    SEARCH_RESULT = "search_result"


class ProfileVerification(StrEnum):
    """What is known about a LinkedIn profile. None of them has been opened."""

    WEBSITE_LINKED = "website_linked"
    EXTERNALLY_DISCOVERED_UNVERIFIED = "externally_discovered_unverified"


_VERIFICATION = {
    ProfileOrigin.COMPANY_WEBSITE: ProfileVerification.WEBSITE_LINKED,
    ProfileOrigin.SEARCH_RESULT: ProfileVerification.EXTERNALLY_DISCOVERED_UNVERIFIED,
}


class ProfileRecord(StrictModel):
    """How a leader's LinkedIn profile was found. The profile itself is never opened."""

    name: str
    linkedin_url: LinkedInProfileUrl
    origin: ProfileOrigin
    source_url: HttpUrl | None = Field(
        description="The page that links it next to the person's name; null for a search result."
    )
    search_query: str | None = None
    search_result_title: str | None = Field(
        default=None, description="Names the person; it or the snippet names the company."
    )


class AgentTool(StrEnum):
    """The tools between which the planner chooses."""

    VISIT_PAGE = "visit_page"
    SEARCH_GOOGLE = "search_google"


class NavigationAction(StrictModel):
    """One use of a tool. Pages that were loaded together share a step."""

    step: int = Field(ge=1)
    tool: AgentTool
    target: str = Field(description="The URL or the search query.")
    reason: str
    outcome: str
    new_links: int = Field(ge=0, description="Promising links not known before.")
    found: list[str] = Field(description="What the program recognised for the first time.")
    missing: list[InformationNeed] = Field(description="What it still looked for after it.")


class StopReason(StrEnum):
    REQUIREMENTS_MET = "requirements_met"
    NOTHING_LEFT = "nothing_left"  # No promising link and no further search.
    STEP_BUDGET = "step_budget"
    PAGE_BUDGET = "page_budget"
    SEARCH_BUDGET = "search_budget"  # Nothing but another search could have helped.
    TIME_BUDGET = "time_budget"
    HOMEPAGE_UNAVAILABLE = "homepage_unavailable"
    ERROR = "error"  # An unexpected problem. The pages loaded before are kept.


class NavigationLog(StrictModel):
    """How the crawler got to its pages, and what it could not find."""

    stop_reason: StopReason
    missing: list[InformationNeed]
    actions: list[NavigationAction]
    search_results: list[SearchResult]

    @property
    def searches(self) -> int:
        return sum(action.tool is AgentTool.SEARCH_GOOGLE for action in self.actions)


# --- Crawl result ------------------------------------------------------------


class PageOutcome(StrEnum):
    """What happened when a page was requested."""

    SUCCESS = "success"
    HTTP_ERROR = "http_error"  # The server answered with an error status.
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"  # The server could not be reached.
    BLOCKED = "blocked"  # The site refuses automated visitors.
    NO_CONTENT = "no_content"  # Loaded, but empty or a "not found" page.
    OFF_SITE = "off_site"  # Redirected to a different domain.
    DISALLOWED = "disallowed"  # robots.txt forbids it, or where it redirected to.
    ERROR = "error"  # An unexpected problem in the crawler itself.


class Rendering(StrEnum):
    """What was wrong with a page's main content when its scripts should have been done."""

    LATE = "late"  # It appeared during a second, longer wait.
    MISSING = "missing"  # It did not. The page may still have a menu or a footer.


class PageResult(StrictModel):
    """One page and how loading it went.

    ``url`` is the address after redirects for a page that loaded, and the
    requested address otherwise.
    """

    url: HttpUrl
    outcome: PageOutcome
    status_code: int | None = None
    error: Text | None = None
    attempts: int = Field(ge=0, description="Times the page was requested.")
    relevance: int = Field(default=0, ge=0, description="Expected usefulness; homepage 100.")
    title: str = ""
    html: str = Field(default="", repr=False, description="Rendered HTML.")
    found_by_search: bool = Field(**_false)
    for_audience: bool = Field(**_false)
    rendering: Rendering | None = Field(
        **_unset, description="Only given if the main content was not there in time."
    )

    @model_validator(mode="after")
    def _outcome_matches_content(self) -> Self:
        succeeded = self.outcome is PageOutcome.SUCCESS
        if bool(self.html) != succeeded or bool(self.error) == succeeded:
            raise ValueError("a page has either html (on success) or an error")
        return self


class CrawlResult(StrictModel):
    """Every page the crawler tried for one company, homepage first."""

    website_url: HttpUrl
    pages: list[PageResult]
    navigation: NavigationLog | None = Field(**_unset)

    def metadata(self) -> "CrawlMetadata":
        """Summarise the crawl in the form used by ``CompanyProfile``.

        The status covers the crawl only. The final profile's status must also
        account for sections that could not be extracted.
        """
        visited = [page.url for page in self.pages if page.attempts]
        successful = [page.url for page in self.pages if page.outcome is PageOutcome.SUCCESS]
        optional = [page.url for page in self.pages if page.attempts and page.for_audience]
        if not successful:
            status = ProcessingStatus.FAILED
        elif not set(visited) <= {*successful, *optional}:
            status = ProcessingStatus.PARTIAL
        else:
            status = ProcessingStatus.COMPLETED
        return CrawlMetadata(
            processing_status=status,
            pages_visited=visited,
            successful_pages=successful,
            optional_pages=optional,
        )


# --- Prepared content --------------------------------------------------------


class ExtractionMethod(StrEnum):
    """Which extractor produced a page's text."""

    TRAFILATURA = "trafilatura"
    BEAUTIFULSOUP = "beautifulsoup"  # Fallback, used when Trafilatura loses too much.
    NONE = "none"


class ContentQuality(StrEnum):
    """How useful a page's text is."""

    GOOD = "good"
    THIN = "thin"  # Very little text.
    BOILERPLATE = "boilerplate"  # Nearly everything on the page is navigation or similar.
    DUPLICATE = "duplicate"  # Its text is already in a more relevant page's document.
    EMPTY = "empty"
    FAILED = "failed"  # The page could not be processed.


class EmailMention(StrictModel):
    """An email address, and the page text it was found in."""

    email: EmailStr
    source_url: HttpUrl
    context: str
    is_domain_linked: bool = Field(**_false, description="The page links to its domain.")


class ProfileMention(StrictModel):
    """A personal LinkedIn profile, and the page text around the link."""

    url: LinkedInProfileUrl
    source_url: HttpUrl
    context: str


class ContentStats(StrictModel):
    """Sizes before and after preparation."""

    html_chars: int = Field(ge=0, description="Raw HTML.")
    cleaned_chars: int = Field(ge=0, description="Main text without repeated passages.")
    text_chars: int = Field(ge=0, description="Text that fitted the token budget.")
    estimated_tokens: int = Field(ge=0, description="Title, description and text.")

    @computed_field
    @property
    def compression_ratio(self) -> float | None:
        """How many times smaller the text is than the HTML."""
        return round(self.html_chars / self.text_chars, 1) if self.text_chars else None


class PageDocument(StrictModel):
    """The useful text of one page. All of it is untrusted website content.

    Emails and profiles come from the whole page, including its footer, and are
    kept even if the text around them did not fit the token budget. A page with
    no text costs no tokens and has nothing to offer the LLM.
    """

    source_url: HttpUrl
    canonical_url: HttpUrl | None
    title: str
    description: str
    language: str | None
    relevance: int
    method: ExtractionMethod
    quality: ContentQuality
    text: str = Field(description="Markdown.")
    emails: list[EmailMention]
    linkedin_profiles: list[ProfileMention]
    stats: ContentStats
    warnings: list[str]
    found_by_search: bool = Field(description="Read for the company's leaders only.", **_false)
    for_audience: bool = Field(description="Read for one group of customers only.", **_false)

    @property
    def is_extra(self) -> bool:
        """Tell whether the page is read for one purpose only, by a request of its own."""
        return self.found_by_search or self.for_audience


class CompanyDocument(StrictModel):
    """Everything the LLM may use for one company, most relevant page first.

    Pages that are read for one purpose only come after all others. ``emails`` has none of
    theirs.
    """

    website_url: HttpUrl
    crawl_metadata: "CrawlMetadata"
    pages: list[PageDocument]
    emails: list[EmailMention] = Field(description="One entry per address.")
    linkedin_profiles: list[ProfileMention] = Field(description="One entry per profile.")
    stats: ContentStats
    navigation: NavigationLog | None = Field(**_unset)


# --- Claims of the LLM -------------------------------------------------------


class Claim(StrictModel):
    """Something the LLM says, and its evidence. Nothing here has been checked.

    The program looks up which page ``source_id`` stands for. The LLM writes fields
    in this order: the quotation comes first, so that the claim is based on it.
    """

    source_id: str
    quote: str


class SentenceClaim(Claim):
    sentence: str


class AudienceClaim(Claim):
    segment: str


class ContactClaim(Claim):
    email: str


class LeaderClaim(Claim):
    name: str
    role: str
    linkedin_url: str | None


class ExtractedClaims(StrictModel):
    """Everything the LLM may return.

    Values are plain strings on purpose. One bad address then costs that claim
    only, not the whole answer. Every key is required: an explicit empty list means
    "not on the pages", while a missing key means a malformed answer.
    """

    company_overview: list[SentenceClaim] = Field(description="Two sentences.")
    target_audience: list[AudienceClaim]
    contact_points: list[ContactClaim]
    leadership: list[LeaderClaim]


# --- Facts -------------------------------------------------------------------


class Evidence(StrictModel):
    """Where a fact came from: a page and the text on it that supports the fact."""

    source_url: HttpUrl
    quote: Text


# Evidence may be empty, so that an unsupported fact stays visible and lowers the
# evidence coverage instead of being given an invented source.
EvidenceList = Annotated[list[Evidence], Field(default_factory=list)]


class CompanyOverview(StrictModel):
    """What the company does, in two sentences."""

    summary: TwoSentenceSummary
    evidence: EvidenceList


class SegmentKind(StrEnum):
    """What a group of users has in common."""

    INDUSTRY = "industry"  # Such as "Healthcare companies" or "Banks".
    COMPANY_TYPE = "company_type"  # Such as "Startups" or "Small businesses".
    ROLE = "role"  # What the users do. It does not say who decides about buying.


class AudienceSegment(StrictModel):
    """One group of intended users or customers."""

    segment: Text
    kind: SegmentKind | None = Field(
        **_unset, description="Only given if the name of the group leaves no doubt."
    )
    evidence: EvidenceList


class ContactDomain(StrEnum):
    """Whose domain a contact address is at."""

    COMPANY = "company"  # The company's website, or a subdomain of it.
    SIMILAR = "similar"  # Another one with its name, to which the contact page links.
    THIRD_PARTY = "third_party"  # Such as an agency that the contact page names.


class ContactPoint(StrictModel):
    """A publicly listed email address."""

    email: EmailStr
    domain: ContactDomain | None = Field(
        **_unset, description="Only given if the address is not at the company's own domain."
    )
    evidence: EvidenceList


class TeamMember(StrictModel):
    """A leader or team member. ``None`` means the detail was not discoverable.

    The evidence is about the name and the role. Where the profile comes from is said by
    ``linkedin_url_source``. Files from before that field existed do not have it.
    """

    name: Text
    role: Text | None = None
    linkedin_url: LinkedInProfileUrl | None = None
    linkedin_url_source: ProfileOrigin | None = Field(**_unset)
    linkedin_verification_status: ProfileVerification | None = Field(**_unset)
    evidence: EvidenceList

    @model_validator(mode="after")
    def _check_profile_source(self) -> Self:
        source = self.linkedin_url_source
        if source and not self.linkedin_url:
            raise ValueError("linkedin_url_source needs a linkedin_url")
        if self.linkedin_verification_status != (_VERIFICATION[source] if source else None):
            raise ValueError("linkedin_verification_status does not fit linkedin_url_source")
        return self

    @classmethod
    def with_profile(cls, record: ProfileRecord | None, **fields: Any) -> Self:
        """Make a member whose profile, if there is one, says where it was found."""
        if record is None:
            return cls(**fields)
        return cls(
            **fields,
            linkedin_url=record.linkedin_url,
            linkedin_url_source=record.origin,
            linkedin_verification_status=_VERIFICATION[record.origin],
        )


Fact = CompanyOverview | AudienceSegment | ContactPoint | TeamMember


class ExtractedFacts(StrictModel):
    """Everything known about a company that was confirmed against its pages.

    Every key is required. An explicit ``null`` or empty list means "not on the
    pages", so nothing can be left out by accident.
    """

    company_overview: CompanyOverview | None
    target_audience: list[AudienceSegment]
    contact_points: list[ContactPoint]
    leadership: list[TeamMember]


# --- Final output ------------------------------------------------------------


class SectionStatus(StrEnum):
    """Outcome of looking for one kind of information."""

    FOUND = "found"
    NOT_FOUND = "not_found"  # Pages were read, but gave no supported information.
    FAILED = "failed"  # Extraction did not work, so availability is unknown.


class ProcessingStatus(StrEnum):
    """Outcome of processing one company."""

    COMPLETED = "completed"  # Every page and section succeeded.
    PARTIAL = "partial"  # Some pages or sections failed.
    FAILED = "failed"  # Every section failed.


T = TypeVar("T")


class Section(StrictModel, Generic[T]):
    """One part of the profile, with its data and how the search for it went."""

    status: SectionStatus
    data: T
    error: Text | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _status_matches_content(self) -> Self:
        if bool(self.data) != (self.status is SectionStatus.FOUND):
            raise ValueError("data must be present if, and only if, status is 'found'")
        if bool(self.error) != (self.status is SectionStatus.FAILED):
            raise ValueError("error must be present if, and only if, status is 'failed'")
        return self


class ConfidenceBasis(StrictModel):
    """The measured inputs behind the confidence score.

    ``app.validator`` documents the formula and sets every field that can be measured.
    """

    evidence_coverage: Score = Field(
        description="Share of extracted facts that have supporting evidence."
    )
    validation_pass_rate: Score = Field(
        description="Share of extracted facts confirmed against the source pages."
    )
    field_coverage: Score | None = Field(
        **_unset, description="Weighted share of the required sections that were found."
    )
    source_coverage: Score | None = Field(
        **_unset, description="Different pages cited, relative to three."
    )
    crawl_coverage: Score | None = Field(
        **_unset, description="Share of the visited pages that loaded."
    )
    candidate_coverage: Score | None = Field(
        **_unset,
        description="Share of the people and user groups recognised on the pages that the "
        "profile has. Left out if none were recognised.",
    )


class CrawlMetadata(StrictModel):
    """Which pages were used, and how processing went overall."""

    processing_status: ProcessingStatus
    pages_visited: list[HttpUrl] = Field(description="Every page attempted.")
    successful_pages: list[HttpUrl] = Field(description="Pages that loaded.")
    optional_pages: list[HttpUrl] = Field(
        **_none_listed,
        description="Visited pages that are extras, each for one group of customers. Whether "
        "they loaded affects neither the status nor the confidence score.",
    )

    @property
    def required_pages(self) -> tuple[int, int]:
        """Return how many pages loaded, and how many were visited, without the optional ones."""
        optional = set(self.optional_pages)
        loaded = sum(url not in optional for url in self.successful_pages)
        return loaded, sum(url not in optional for url in self.pages_visited)

    @model_validator(mode="after")
    def _pages_are_consistent(self) -> Self:
        for pages in (self.pages_visited, self.successful_pages, self.optional_pages):
            if len(set(pages)) != len(pages):
                raise ValueError("a page must not be listed twice")
        if not set(self.successful_pages) <= set(self.pages_visited):
            raise ValueError("successful_pages must all appear in pages_visited")
        if not set(self.optional_pages) <= set(self.pages_visited):
            raise ValueError("optional_pages must all appear in pages_visited")
        return self


class CompanyProfile(StrictModel):
    """The final result for one company, as written to ``output/``.

    ``confidence_score`` is calculated by the pipeline from ``confidence_basis``.
    Both are required, so an unscored profile cannot be created by accident.
    """

    website_url: HttpUrl
    company_overview: Section[CompanyOverview | None]
    target_audience: Section[list[AudienceSegment]]
    contact_points: Section[list[ContactPoint]]
    leadership: Section[list[TeamMember]]
    confidence_score: Score
    confidence_basis: ConfidenceBasis
    crawl_metadata: CrawlMetadata

    @model_validator(mode="after")
    def _statuses_are_consistent(self) -> Self:
        sections = (
            self.company_overview,
            self.target_audience,
            self.contact_points,
            self.leadership,
        )
        crawl = self.crawl_metadata
        failed = [section.status is SectionStatus.FAILED for section in sections]
        loaded, required = crawl.required_pages
        if not crawl.successful_pages and not all(failed):
            raise ValueError("every section must be 'failed' when no page was loaded")

        if all(failed):
            expected = ProcessingStatus.FAILED
        elif any(failed) or loaded < required:
            expected = ProcessingStatus.PARTIAL
        else:
            expected = ProcessingStatus.COMPLETED
        if crawl.processing_status is not expected:
            raise ValueError(f"processing_status must be '{expected}' for this result")
        return self

    @model_validator(mode="after")
    def _evidence_comes_from_crawled_pages(self) -> Self:
        facts: list[Fact] = [
            *self.target_audience.data,
            *self.contact_points.data,
            *self.leadership.data,
        ]
        if self.company_overview.data:
            facts.append(self.company_overview.data)
        cited = {item.source_url for fact in facts for item in fact.evidence}
        unknown = cited - set(self.crawl_metadata.successful_pages)
        if unknown:
            pages = ", ".join(sorted(str(url) for url in unknown))
            raise ValueError(f"evidence cites pages that were not loaded: {pages}")
        return self
