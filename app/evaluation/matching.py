"""Comparing a profile with the gold facts, statement by statement.

Every statement of a profile gets one verdict:

* *Correct*: it has an accepted wording of a verified fact.
* *Incorrect*: the benchmark knows this field of the company, but not this value. Saying
  a fact twice is also incorrect the second time, and so is a value for something that
  the company does not publish.
* *Not scored*: the benchmark has nothing verified to compare it with.

A verified fact that no statement matches is missed. Names, titles and LinkedIn profiles
are statements of their own: a wrong title stays wrong next to the right name.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import Field

from app.evaluation.dataset import (
    FactCategory,
    GoldCompany,
    GoldFact,
    VerificationStatus,
    comparison_key,
)
from app.evaluation.normalize import url_key
from app.evaluation.phrases import read_claims
from app.evaluation.sources import Sources
from app.schemas import CompanyProfile, SectionStatus, StrictModel, TeamMember

SECTIONS = {
    FactCategory.OVERVIEW: "company_overview",
    FactCategory.AUDIENCE: "target_audience",
    FactCategory.EMAIL: "contact_points",
    FactCategory.LEADER: "leadership",
    FactCategory.TITLE: "leadership",
    FactCategory.LINKEDIN: "leadership",
}


class Verdict(StrEnum):
    CORRECT = "correct"  # A true positive.
    INCORRECT = "incorrect"  # A false positive.
    NOT_SCORED = "not_scored"


class MissReason(StrEnum):
    """Where a fact was lost. This tells crawling problems from extraction problems."""

    NO_PROFILE = "no_profile"  # There is no profile of the company.
    FAILED = "failed"  # The section of the profile has the status "failed".
    OTHER_VALUE = "other_value"  # The person has another title or LinkedIn profile.
    OVERLOOKED = "overlooked"  # The crawl loaded the page that the gold dataset cites.
    NAMED_ELSEWHERE = "named_elsewhere"  # Not that one, but another that names the fact.
    PAGE_NOT_VISITED = "page_not_visited"  # No captured page that it loaded has the fact.


class Statement(StrictModel):
    """One statement of a profile, and what the benchmark says about it."""

    company: str
    field: FactCategory
    person: str | None = Field(description="Whose title or LinkedIn profile it is.")
    value: str = Field(
        description="In the words of the profile. For an overview: the gold claim that it "
        "makes, or its words that no claim explains."
    )
    verdict: Verdict
    reason: str | None = Field(description="Why it is not correct.")
    fact_id: str | None = Field(description="The gold fact that it matches.")


class MissedFact(StrictModel):
    """A verified fact that the profile does not have: a false negative."""

    company: str
    field: FactCategory
    person: str | None
    value: str
    reason: MissReason
    source_url: str
    fact_id: str


@dataclass(frozen=True, slots=True)
class CompanyMatch:
    company: str
    statements: list[Statement]
    missed: list[MissedFact]
    abstentions: list[str]  # IDs of unavailable facts that the profile rightly leaves out.


def match_company(
    company: GoldCompany,
    facts: Sequence[GoldFact],
    profile: CompanyProfile | None,
    sources: Sources,
) -> CompanyMatch:
    """Judge all statements about a company, and find out what is missing.

    Without a profile, all verified facts are missed. The sources only help to say why a
    fact is missing.
    """
    comparison = _Comparison(company, facts)
    if profile:
        comparison.read(profile)
    statements = comparison.statements
    return CompanyMatch(
        company=company.domain,
        statements=statements,
        missed=[
            MissedFact(
                company=company.domain,
                field=fact.category,
                person=fact.person,
                value=fact.value or "",
                reason=_miss_reason(fact, profile, statements, sources),
                source_url=str(fact.source_url),
                fact_id=fact.id,
            )
            for fact in facts
            if fact.is_verified and fact.id not in comparison.found
        ],
        abstentions=[
            fact.id
            for fact in facts
            if fact.status is VerificationStatus.UNAVAILABLE
            and profile
            and _is_left_out(fact, profile, statements)
        ],
    )


class _Comparison:
    """Judges the statements about one company in turn, and remembers what was found."""

    def __init__(self, company: GoldCompany, facts: Sequence[GoldFact]) -> None:
        self._company = company
        self._facts = facts
        self.found: set[str] = set()  # IDs of the verified facts.
        self.statements: list[Statement] = []

    def read(self, profile: CompanyProfile) -> None:
        if profile.company_overview.data:
            self._read_overview(profile.company_overview.data.summary)
        for segment in profile.target_audience.data:
            self._compare(FactCategory.AUDIENCE, segment.segment)
        for contact in profile.contact_points.data:
            self._compare(FactCategory.EMAIL, contact.email)
        for member in profile.leadership.data:
            self._read_leader(member)

    def _read_overview(self, summary: str) -> None:
        """Split a free text into the claims that it makes, and everything else it says."""
        claims = self._about(FactCategory.OVERVIEW)
        phrases = [claim.accepted for claim in claims]
        reading = read_claims(summary, phrases, self._company.names)
        for claim in (claims[index] for index in reading.found):
            self._judge(FactCategory.OVERVIEW, claim.value or "", claims, claim)
        for words in reading.unexplained:
            self._judge(FactCategory.OVERVIEW, words, claims, None)

    def _read_leader(self, member: TeamMember) -> None:
        name = self._compare(FactCategory.LEADER, member.name)
        person = next((fact.value for fact in self._facts if fact.id == name.fact_id), None)
        profile_url = str(member.linkedin_url) if member.linkedin_url else None
        for field, value in (
            (FactCategory.TITLE, member.role),
            (FactCategory.LINKEDIN, profile_url),
        ):
            if value and person:
                self._compare(field, value, person)
            elif value:  # Nothing can be said about a person whom the benchmark lacks.
                self._add(field, value, member.name, name.verdict, name.reason)

    def _compare(self, field: FactCategory, value: str, person: str | None = None) -> Statement:
        known = self._about(field, person)
        key = comparison_key(field, value)
        match = next(
            (
                fact
                for fact in known
                if any(key == comparison_key(field, wording) for wording in fact.accepted)
            ),
            None,
        )
        return self._judge(field, value, known, match, person)

    def _judge(
        self,
        field: FactCategory,
        value: str,
        known: Sequence[GoldFact],
        match: GoldFact | None,
        person: str | None = None,
    ) -> Statement:
        verdict, reason = Verdict.CORRECT, None
        if match is None:
            verdict, reason = _judge_unknown(known)
        elif not match.is_verified:
            verdict, reason = Verdict.NOT_SCORED, "an open question in the benchmark"
        elif match.id in self.found:
            verdict, reason = Verdict.INCORRECT, f"repeats {match.value!r}"
        else:
            self.found.add(match.id)
        return self._add(field, value, person, verdict, reason, match.id if match else None)

    def _add(
        self,
        field: FactCategory,
        value: str,
        person: str | None,
        verdict: Verdict,
        reason: str | None,
        fact_id: str | None = None,
    ) -> Statement:
        statement = Statement(
            company=self._company.domain,
            field=field,
            person=person,
            value=value,
            verdict=verdict,
            reason=reason,
            fact_id=fact_id,
        )
        self.statements.append(statement)
        return statement

    def _about(self, field: FactCategory, person: str | None = None) -> list[GoldFact]:
        return [
            fact for fact in self._facts if fact.category is field and fact.person == person
        ]


def _judge_unknown(known: Sequence[GoldFact]) -> tuple[Verdict, str]:
    """Judge a value that matches none of the facts about this field, or this person."""
    verified = [fact for fact in known if fact.is_verified]
    if verified and verified[0].person:
        return Verdict.INCORRECT, f"the benchmark says {verified[0].value!r}"
    if verified:
        return Verdict.INCORRECT, "not in the benchmark"
    if any(fact.status is VerificationStatus.UNAVAILABLE for fact in known):
        return Verdict.INCORRECT, "not published on any of the pages checked"
    return Verdict.NOT_SCORED, "the benchmark has nothing verified to compare it with"


def _miss_reason(
    fact: GoldFact,
    profile: CompanyProfile | None,
    statements: Sequence[Statement],
    sources: Sources,
) -> MissReason:
    if profile is None:
        return MissReason.NO_PROFILE
    if _has_failed(fact.category, profile):
        return MissReason.FAILED
    if fact.person and _is_stated(fact.category, fact.person, statements):
        return MissReason.OTHER_VALUE
    visited = {url_key(str(url)) for url in profile.crawl_metadata.successful_pages}
    if url_key(str(fact.source_url)) in visited:
        return MissReason.OVERLOOKED
    if sources.any_states(fact, visited):
        return MissReason.NAMED_ELSEWHERE
    return MissReason.PAGE_NOT_VISITED


def _is_left_out(
    fact: GoldFact, profile: CompanyProfile, statements: Sequence[Statement]
) -> bool:
    """Tell whether a profile was right to be silent about an unavailable fact.

    A failed section is silent about everything, and so is a profile that lacks the
    person. Neither is an achievement.
    """
    if _has_failed(fact.category, profile) or _is_stated(fact.category, fact.person, statements):
        return False
    return not fact.person or any(
        statement.field is FactCategory.LEADER
        and comparison_key(FactCategory.LEADER, statement.value)
        == comparison_key(FactCategory.LEADER, fact.person)
        for statement in statements
    )


def _has_failed(field: FactCategory, profile: CompanyProfile) -> bool:
    return getattr(profile, SECTIONS[field]).status is SectionStatus.FAILED


def _is_stated(field: FactCategory, person: str | None, statements: Sequence[Statement]) -> bool:
    return any(item.field is field and item.person == person for item in statements)
