"""Evidence evaluation: can what a profile says be traced to its source?

A citation holds up if

1. its address is on the company's own website, and was loaded in the crawl, and
2. its quotation is on that page word for word, apart from white space.

A fact is supported if the quotations that hold up contain it: an email address, the name
of a user group, a person's name and position, or every claim of an overview. Without such
a quotation, it is unsupported. A LinkedIn profile has to be linked on a loaded page.

Whether a quotation is on its page was looked up by ``app.evaluation.capture``. One that was
not looked up yet cannot be checked, and does not count as support.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import Field

from app.evaluation.dataset import FactCategory, GoldCompany, GoldFact
from app.evaluation.normalize import is_on_site, profile_key, url_key
from app.evaluation.phrases import contains_phrase, read_claims
from app.evaluation.predictions import fact_label, profile_facts
from app.evaluation.sources import QuoteStatus, Sources, contains_address
from app.schemas import (
    AudienceSegment,
    CompanyOverview,
    CompanyProfile,
    ContactPoint,
    Fact,
    StrictModel,
    TeamMember,
)


class EvidenceProblem(StrictModel):
    """A fact without sufficient evidence, or a citation that does not hold up."""

    company: str
    section: str
    value: str
    problem: str
    source_url: str | None = None


class EvidenceMetrics(StrictModel):
    """Counts and rates. A rate is null if there is nothing to measure."""

    facts: int = Field(description="Items of the profile; an overview is one.")
    facts_cited: int = Field(description="With at least one citation.")
    facts_supported: int = Field(description="Traced to their source.")
    citation_coverage: float | None = Field(description="facts_cited / facts")
    unsupported_claim_rate: float | None = Field(description="1 - facts_supported / facts")
    quotations: int
    quotations_exact: int
    quotations_not_found: int
    quotations_not_checked: int = Field(description="Not looked up on the cited page yet.")
    quotation_validity: float | None = Field(description="quotations_exact / quotations")
    source_urls_valid: int = Field(description="On the company's site, and loaded.")
    source_url_validity: float | None = Field(description="source_urls_valid / quotations")
    rejected_claims: int | None = Field(
        description="Claims that the extraction itself rejected; null if that is not known."
    )


@dataclass(slots=True)
class EvidenceCounts:
    """What was counted. Counts of several companies can be added."""

    facts: int = 0
    facts_cited: int = 0
    facts_supported: int = 0
    quotations: int = 0
    quotations_exact: int = 0
    quotations_not_found: int = 0
    quotations_not_checked: int = 0
    source_urls_valid: int = 0

    def __add__(self, other: "EvidenceCounts") -> "EvidenceCounts":
        return EvidenceCounts(
            *(getattr(self, name) + getattr(other, name) for name in self.__slots__)
        )

    def metrics(self, rejected_claims: int | None) -> EvidenceMetrics:
        return EvidenceMetrics(
            **{name: getattr(self, name) for name in self.__slots__},
            citation_coverage=_rate(self.facts_cited, self.facts),
            unsupported_claim_rate=_rate(self.facts - self.facts_supported, self.facts),
            quotation_validity=_rate(self.quotations_exact, self.quotations),
            source_url_validity=_rate(self.source_urls_valid, self.quotations),
            rejected_claims=rejected_claims,
        )


def check_evidence(
    profile: CompanyProfile,
    company: GoldCompany,
    facts: Sequence[GoldFact],
    sources: Sources,
) -> tuple[EvidenceCounts, list[EvidenceProblem]]:
    """Check every citation of a profile, and which of its facts are supported.

    The gold facts are only needed to split the overview into claims.
    """
    counts, problems = EvidenceCounts(), []
    loaded = {url_key(str(url)) for url in profile.crawl_metadata.successful_pages}
    linked = {
        profile_key(link.url)
        for page in sources.pages()
        if url_key(str(page.url)) in loaded
        for link in page.links
    }
    claims = [fact for fact in facts if fact.category is FactCategory.OVERVIEW]
    for section, fact in profile_facts(profile):
        value = fact_label(fact)
        proof = []
        for citation in fact.evidence:
            url = str(citation.source_url)
            url_problem = _url_problem(url, company.domain, loaded)
            status = sources.quote_status(url, citation.quote)
            counts.quotations += 1
            counts.quotations_exact += status is QuoteStatus.EXACT
            counts.quotations_not_found += status is QuoteStatus.NOT_FOUND
            counts.quotations_not_checked += status is QuoteStatus.NOT_CHECKED
            counts.source_urls_valid += url_problem is None
            if problem := url_problem or _QUOTE_PROBLEMS.get(status):
                problems.append(_problem(company, section, value, problem, url))
            else:
                proof.append(citation.quote)
        unproven = _unproven_parts(fact, proof, claims, company.names)
        if isinstance(fact, TeamMember) and fact.linkedin_url:
            if profile_key(str(fact.linkedin_url)) not in linked:
                unproven.append(str(fact.linkedin_url))
        counts.facts += 1
        counts.facts_cited += bool(fact.evidence)
        counts.facts_supported += not unproven
        if not fact.evidence:
            problems.append(_problem(company, section, value, "it has no evidence"))
        elif proof and unproven:
            parts = ", ".join(map(repr, unproven))
            problems.append(_problem(company, section, value, f"no valid evidence for {parts}"))
    return counts, problems


_QUOTE_PROBLEMS = {
    QuoteStatus.NOT_FOUND: "the quotation is not on the cited page",
    QuoteStatus.NOT_CHECKED: "not looked up yet; run python -m app.evaluation.capture",
}


def _url_problem(url: str, domain: str, loaded: set[str]) -> str | None:
    if not is_on_site(url, domain):
        return "the source is not on the company's website"
    if url_key(url) not in loaded:
        return "the source was not loaded in the crawl"
    return None


def _unproven_parts(
    fact: Fact, quotes: Sequence[str], claims: Sequence[GoldFact], names: Sequence[str]
) -> list[str]:
    """Return the parts of a fact that none of the quotations contains."""
    match fact:
        case CompanyOverview():
            phrases = [claim.accepted for claim in claims]
            stated = read_claims(fact.summary, phrases, names)
            proven = {index for quote in quotes for index in read_claims(quote, phrases).found}
            return [
                *(claims[index].value or "" for index in stated.found if index not in proven),
                *(words for words in stated.unexplained if not _is_quoted(words, quotes)),
            ]
        case AudienceSegment():
            parts = [fact.segment]
        case ContactPoint():
            is_quoted = any(contains_address(quote, fact.email) for quote in quotes)
            return [] if is_quoted else [fact.email]
        case TeamMember():
            parts = [fact.name, *([fact.role] if fact.role else [])]
    return [part for part in parts if not _is_quoted(part, quotes)]


def _is_quoted(words: str, quotes: Sequence[str]) -> bool:
    return any(contains_phrase(quote, words) for quote in quotes)


def _problem(
    company: GoldCompany, section: str, value: str, problem: str, url: str | None = None
) -> EvidenceProblem:
    return EvidenceProblem(
        company=company.domain, section=section, value=value, problem=problem, source_url=url
    )


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None
