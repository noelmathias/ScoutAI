"""Result validation: what the LLM claims, checked against the pages themselves.

The LLM proposes, this module decides. A claim becomes a fact only if

1. it cites a source that was really sent,
2. its quotation is on that page word for word, ignoring white space only, and
3. the quotation supports the claim. Each kind of claim has its own rules below.

The rules are deterministic and prefer losing a true claim over keeping a false one.
Rejected claims are kept with the reason, for the metrics and for a second attempt.

``score_confidence`` calculates the confidence score from the same measurements.
"""

import re
from collections.abc import Callable, Hashable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import product
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import ValidationError

from app.candidates import Group, find_groups
from app.contacts import judge_address
from app.highlights import OWN_STAFF, PAPERWORK, is_customer_story
from app.leadership import NotConfirmed, find_statement
from app.leads import find_profile
from app.pagetext import (
    ADDRESSES_READER,
    WORD,
    PageText,
    Source,
    plain,
    sentences,
    words_pattern,
)
from app.passages import EMAIL, fingerprint
from app.schemas import (
    AudienceClaim,
    AudienceSegment,
    Claim,
    CompanyDocument,
    CompanyOverview,
    ConfidenceBasis,
    ContactClaim,
    ContactDomain,
    ContactPoint,
    CrawlMetadata,
    EmailMention,
    Evidence,
    ExtractedClaims,
    ExtractedFacts,
    LeaderClaim,
    ProfileMention,
    ProfileOrigin,
    ProfileRecord,
    SectionStatus,
    SentenceClaim,
    TeamMember,
)
from app.segments import (
    classify_segment,
    group_key,
    is_industry,
    is_software_agent,
    is_thing,
    names_people,
    only_describes,
    other_number,
    tidy_name,
    without_praise,
    words_of,
)
from app.urls import brand_pattern, is_industry_page, site_domain

MIN_QUOTE_WORDS = 3
MIN_MOVED_QUOTE_WORDS = 5  # Shorter ones may be on another page by coincidence.
MAX_QUOTE_CHARS = 500
MIN_SENTENCE_SUPPORT = 0.5  # Share of an overview sentence's words that its quotation has.
MAX_SEGMENT_EVIDENCE = 3
MIN_FOUND_SUPPORT = 0.75  # The same for a quotation that the program had to look for.

C = TypeVar("C", bound=Claim)
F = TypeVar("F")

# --- Reports -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rejection:
    """A claim that was not accepted, or a detail that was removed from one."""

    section: str
    claim: str
    reason: str


@dataclass(frozen=True, slots=True)
class CheckedClaim:
    """What became of one claim of the LLM."""

    section: str
    statement: str  # What is claimed, without the quotation. Equal for repeated claims.
    is_supported: bool = False
    is_verified: bool = False  # The quotation is on the cited page.
    is_corrected: bool = False  # It is on another page than the cited one.
    is_optional: bool = False  # It is about an extra page, made for one group of customers.


OverviewSentence = tuple[str, list[Evidence]]


@dataclass(slots=True)
class ValidationReport:
    """The confirmed facts, and how many claims it took to get them.

    A repeated claim counts once, in the same answer or a later one. Otherwise, repeating
    a confirmed claim would improve the statistics and the score.
    """

    facts: ExtractedFacts
    checked: list[CheckedClaim] = field(default_factory=list)  # Including repeated ones.
    added_by_program: int = 0  # Contact addresses that the LLM left out.
    profiles: list[ProfileRecord] = field(default_factory=list)  # Where they were found.
    rejections: list[Rejection] = field(default_factory=list)
    sentences: list[OverviewSentence] = field(default_factory=list)  # Confirmed ones, all of them.
    # Rejected for addressing the reader, and true without that. Only for want of better ones.
    spare_sentences: list[OverviewSentence] = field(default_factory=list)
    slogans: list[str] = field(default_factory=list)  # The titles and descriptions of all pages.

    @property
    def overview_problem(self) -> str | None:
        """Say why the overview could be better, although each of its sentences is confirmed."""
        overview = self.facts.company_overview
        return _overview_problem(overview, self.sentences, self.slogans) if overview else None

    def with_spare_sentences(self) -> "ValidationReport":
        """Complete a missing overview with sentences that only addressed the reader."""
        said = [*self.sentences, *self.spare_sentences]
        overview = self.facts.company_overview or _best_overview([], said, self.slogans)
        facts = self.facts.model_copy(update={"company_overview": overview})
        return replace(self, facts=facts, sentences=said)

    @property
    def claims(self) -> int:
        return len(self._distinct_claims())

    @property
    def claims_supported(self) -> int:
        return sum(same[0].is_supported for same in self._distinct_claims())

    @property
    def quotations_verified(self) -> int:
        """Count the claims that cite the right page every time, so repeating hides nothing."""
        return sum(all(c.is_verified for c in same) for same in self._distinct_claims())

    @property
    def sources_corrected(self) -> int:
        return sum(any(c.is_corrected for c in same) for same in self._distinct_claims())

    @property
    def rejected_optional(self) -> int:
        """Count the rejected claims that no required page led to."""
        return sum(
            not same[0].is_supported and all(c.is_optional for c in same)
            for same in self._distinct_claims()
        )

    def _distinct_claims(self) -> list[list[CheckedClaim]]:
        """Put repeated claims together.

        Confirmed claims are the same if they end up as one entry of the profile. A claim
        that was confirmed once and rejected once counts as two, because one was wrong.
        """
        audience = "target_audience"
        entries = _entry_names(
            c.statement for c in self.checked if c.is_supported and c.section == audience
        )
        same: dict[Hashable, list[CheckedClaim]] = {}
        for claim in self.checked:
            is_segment = claim.is_supported and claim.section == audience
            statement = entries[claim.statement] if is_segment else claim.statement
            key = (claim.section, claim.is_supported, statement)
            same.setdefault(key, []).append(claim)
        return list(same.values())

    def has_rejections(self, section: str) -> bool:
        return any(rejection.section == section for rejection in self.rejections)

    def merge(self, later: "ValidationReport") -> "ValidationReport":
        """Add what a later answer found, and the claims that it took.

        Claims rejected the first time still count, so a second attempt cannot hide
        that the first one was wrong.
        """
        mine, theirs = self.facts, later.facts
        leadership = _distinct_people(mine.leadership + theirs.leadership)
        kept = {(member.name, member.linkedin_url) for member in leadership}
        profiles = {(p.name, p.linkedin_url): p for p in (*later.profiles, *self.profiles)}
        said = list(_distinct([*self.sentences, *later.sentences], _sentence_key))
        return ValidationReport(
            facts=ExtractedFacts(
                company_overview=_best_overview(
                    [mine.company_overview, theirs.company_overview], said, self.slogans
                ),
                target_audience=_distinct_groups(mine.target_audience + theirs.target_audience),
                contact_points=mine.contact_points or theirs.contact_points,
                leadership=leadership,
            ),
            checked=[*self.checked, *later.checked],
            added_by_program=self.added_by_program,
            profiles=[profile for key, profile in profiles.items() if key in kept],
            rejections=list(dict.fromkeys([*self.rejections, *later.rejections])),
            sentences=said,
            spare_sentences=[*self.spare_sentences, *later.spare_sentences],
            slogans=self.slogans,
        )


# --- Validation --------------------------------------------------------------


def validate_claims(
    claims: ExtractedClaims, document: CompanyDocument, sources: Sequence[Source]
) -> ValidationReport:
    """Turn the claims that hold up into facts, and record why the others do not."""
    return _Validator(document, sources).run(claims)


class _Validator:
    def __init__(self, document: CompanyDocument, sources: Sequence[Source]) -> None:
        self._document = document
        self._pages = {source.id: PageText(source) for source in sources}
        self._audience_pages = {source.id for source in sources if source.page.for_audience}
        self._domain = site_domain(str(document.website_url))
        self._brand = brand_pattern(self._domain)
        self._report = ValidationReport(
            ExtractedFacts(
                company_overview=None, target_audience=[], contact_points=[], leadership=[]
            ),
            slogans=[text for page in self._pages.values() for text in page.texts[1:]],
        )

    def run(self, claims: ExtractedClaims) -> ValidationReport:
        overview = _distinct(
            self._check("company_overview", claims.company_overview, self._sentence, _sentence_key),
            _sentence_key,
        )
        self._report.sentences = overview
        groups = [single for claim in claims.target_audience for single in _split_groups(claim)]
        audience = self._check("target_audience", groups, self._segment, _segment_key)
        contacts = self._check(
            "contact_points", claims.contact_points, self._contact, _contact_key
        )
        leaders = self._check("leadership", claims.leadership, self._leader, _person_key)
        self._report.facts = ExtractedFacts(
            company_overview=self._overview(overview),
            target_audience=_distinct_groups(audience),
            contact_points=self._complete(_distinct(contacts, _contact_key)),
            leadership=_distinct_people(leaders),
        )
        return self._report

    def _check(
        self,
        section: str,
        claims: Iterable[C],
        rule: Callable[[C, PageText, str], F],
        key: Callable[[F], str],
    ) -> list[F]:
        """Apply the rule of a section to its claims, and record the results.

        Facts with the same ``key`` are the same claim.
        """
        facts = []
        for claim in claims:
            values = claim.model_dump(exclude={"source_id", "quote", "linkedin_url"}).values()
            statement = plain(", ".join(values))
            page = problem = None
            try:
                page, quote = self._find_quotation(claim)
                fact = rule(claim, page, quote)
            except NotConfirmed as exc:
                problem = str(exc)
            except ValidationError as exc:
                problem = exc.errors()[0]["msg"]
            else:
                facts.append(fact)
            if problem is not None:
                self._reject(section, statement[:MAX_QUOTE_CHARS], problem)
            self._report.checked.append(
                CheckedClaim(
                    section,
                    key(fact) if problem is None else _normalised(statement),
                    is_supported=problem is None,
                    is_verified=page is not None and page.id == claim.source_id,
                    is_corrected=page is not None and page.id != claim.source_id,
                    is_optional=claim.source_id in self._audience_pages,
                )
            )
        return facts

    def _reject(self, section: str, claim: str, reason: str) -> None:
        rejection = Rejection(section, claim, reason)
        if rejection not in self._report.rejections:
            self._report.rejections.append(rejection)

    def _find_quotation(self, claim: Claim) -> tuple[PageText, str]:
        """Look the quotation up in the page that the claim cites.

        The model sometimes copies a sentence exactly, but mixes up the page numbers.
        The source is corrected then. It still counts as a mistake in the score.
        """
        page = self._pages.get(claim.source_id)
        if page is None:
            raise NotConfirmed("cites a source that does not exist")
        quote = plain(claim.quote)
        if len(quote) > MAX_QUOTE_CHARS:
            raise NotConfirmed("the quotation is too long")
        length = len(re.findall(r"\w+", quote))
        if length < MIN_QUOTE_WORDS:
            raise NotConfirmed("the quotation is too short to prove anything")
        if page.contains(quote):
            return page, quote
        others = [other for other in self._pages.values() if other.contains(quote)]
        if not others or length < MIN_MOVED_QUOTE_WORDS:
            raise NotConfirmed("the quotation is not on the cited page")
        return others[0], quote

    # --- Overview and audience -----------------------------------------------

    def _sentence(
        self, claim: SentenceClaim, page: PageText, quote: str
    ) -> tuple[str, list[Evidence]]:
        """Check that a sentence says what its quotation says, and adds no details.

        Sentences are free text, so this cannot prove them true. It does catch names that
        the pages never mention, numbers that the quotation does not have, and sentences
        about something else.
        """
        sentence = plain(claim.sentence)
        if ADDRESSES_READER.search(sentence):
            reworded = re.sub(r"\byour\b", "the customer's", sentence)
            if not ADDRESSES_READER.search(reworded):
                with suppress(NotConfirmed):
                    claim = claim.model_copy(update={"sentence": reworded})
                    self._report.spare_sentences.append(self._sentence(claim, page, quote))
            raise NotConfirmed('it says "you" or "we" instead of describing the company')
        without_brand = re.sub(self._brand, " ", sentence, flags=re.IGNORECASE)
        names = re.findall(r"(?<=\s)[A-Z]\w+", without_brand)
        unknown = [name for name in names if not self._is_on_pages(name)]
        if unknown:
            raise NotConfirmed(f"the pages do not mention {', '.join(unknown)}")
        stems = _key_stems(without_brand)
        quotes = [quote]
        if _support(stems, quote) < MIN_SENTENCE_SUPPORT or page.is_testimonial(quote):
            page, quotes = self._find_better_quotation(stems, page)
        if not set(_NUMBER.findall(sentence)) <= set(_NUMBER.findall(" ".join(quotes))):
            raise NotConfirmed("the quotation does not have the same numbers")
        corrected = _with_the_right_actor(sentence, quotes[0])
        if corrected != sentence:
            reason = "corrected, because customers do this and not the company"
            self._reject("company_overview", sentence[:MAX_QUOTE_CHARS], reason)
            sentence = corrected
        if sentence[-1] not in ".!?":
            sentence += "."
        return sentence, [Evidence(source_url=page.url, quote=text) for text in quotes]

    def _find_better_quotation(
        self, stems: set[str], cited: PageText
    ) -> tuple[PageText, list[str]]:
        """Find a passage that says what the LLM wrote, if it quoted the wrong one.

        The passage must match more closely than one that the LLM chose itself. It may
        need its heading: "One calendar for clinics" / "Reminders and online booking".
        """
        pages = [cited, *(page for page in self._pages.values() if page is not cited)]
        passages = [
            (page, quotes)
            for page in pages
            for text, heading in page.statements_with_headings()
            for sentence in sentences(text)
            if len(sentence) <= MAX_QUOTE_CHARS
            for quotes in ([sentence], [sentence, heading])
            if quotes[-1]
        ]
        support, best = 0.0, (cited, [""])
        for page, quotes in passages:
            # The heading must add something, or the sentence alone is the better proof.
            if (found := _support(stems, " ".join(quotes))) > support:
                support, best = found, (page, quotes)
        if support < MIN_FOUND_SUPPORT:
            raise NotConfirmed("the quotation does not say this, nor does the company elsewhere")
        return best

    def _is_on_pages(self, name: str) -> bool:
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        return any(pattern.search(text) for page in self._pages.values() for text in page.texts)

    def _overview(self, parts: list[OverviewSentence]) -> CompanyOverview | None:
        if len(parts) != 2:
            return None  # With one sentence missing, there is no two-sentence summary.
        try:
            return _joined(*parts)
        except ValidationError as exc:
            summary = " ".join(text for text, _ in parts)
            self._reject("company_overview", summary, exc.errors()[0]["msg"])
            return None

    def _segment(self, claim: AudienceClaim, page: PageText, quote: str) -> AudienceSegment:
        """Check that the quotation itself names the group."""
        segment = plain(claim.segment)
        if not _key_stems(segment):
            raise NotConfirmed("too general to be a segment")
        if is_thing(segment):
            raise NotConfirmed("this is a thing, not a group of customers")
        if page.id in self._audience_pages:
            return self._dedicated_segment(segment, page, quote)
        reason = None
        if not _says_all_of(segment, quote):
            reason = "the quotation does not name this group"
        elif page.is_testimonial(quote):
            reason = "the quotation is a testimonial, not the company's own words"
        elif OWN_STAFF.search(quote):
            reason = "the quotation is about the company's own staff"
        elif PAPERWORK.search(quote):
            reason = "the quotation is about a form or a legal text, not the product"
        elif is_customer_story(quote, self._brand):
            reason = "the quotation is about a single customer"
        if reason:
            page, quote = self._find_audience(segment, page, reason)
        name = tidy_name(segment)
        evidence = [
            Evidence(source_url=page.url, quote=quote),
            *self._statements_elsewhere(name, page),
        ][:MAX_SEGMENT_EVIDENCE]
        return AudienceSegment(
            segment=name,
            kind=classify_segment(name, [item.quote for item in evidence]),
            evidence=evidence,
        )

    def _dedicated_segment(self, segment: str, page: PageText, quote: str) -> AudienceSegment:
        """Check the group of a page that seems to be made for a single one.

        The page can just as well be about a feature, and the LLM then names that instead.
        So the page must say that the group uses the product or that it is made for it, in
        words that stand for people or organisations. Any line that does is the evidence.
        "Trusted by 50 million developers" tells who uses the product, on whatever page it
        stands, so it only counts on a page that is about that group.
        """
        segment = without_praise(segment)
        # "Acme for Agents": the page tells which kind of agents.
        about_software = segment.lower() == "agents" and any(
            is_software_agent(match) for match in re.findall(r"\w+ agents", " ".join(page.texts))
        )
        if about_software or is_software_agent(segment):
            raise NotConfirmed("this is software, not a group of customers")
        lines = [quote, *page.texts[1:], *page.headings()]
        lines += [sentence for text in page.statements() for sentence in sentences(text)]
        main_heading = next((block.text for block in page.blocks if block.level == 1), "")
        subject = f"{urlsplit(str(page.url)).path} {page.title} {main_heading}"
        is_the_subject = _says_all_of(segment, subject)
        patterns = _customer_patterns(segment, self._brand)
        if is_industry_page(str(page.url)):  # The website itself calls it an industry.
            patterns.append(re.compile(rf"\b(?P<group>{_name_pattern(segment)})\b", re.IGNORECASE))
        for pattern in patterns:
            for line in dict.fromkeys(lines):
                if (
                    (match := pattern.search(line))
                    and (is_the_subject or not _WHO_USES_IT.search(line[: match.start("group")]))
                    and MIN_QUOTE_WORDS <= len(re.findall(r"\w+", line))
                    and len(line) <= MAX_QUOTE_CHARS
                    and not page.is_testimonial(line)
                    and not OWN_STAFF.search(line)
                    and not PAPERWORK.search(line)
                    and not is_customer_story(line, self._brand)
                ):
                    name = tidy_name(match["group"])
                    return AudienceSegment(
                        segment=name,
                        kind=classify_segment(name, [line]),
                        evidence=[Evidence(source_url=page.url, quote=line)],
                    )
        raise NotConfirmed("the page does not name this as a group of customers")

    @cached_property
    def _groups(self) -> list[Group]:
        return find_groups(list(self._pages.values()), self._brand)

    def _statements_elsewhere(self, segment: str, cited: PageText) -> list[Evidence]:
        """Collect what other pages say about the same group.

        Only for a segment that is nothing but the group's name. "Developers in banks" is
        not proved by a sentence about developers.
        """
        return [
            Evidence(source_url=self._pages[statement.source_id].url, quote=statement.text)
            for group in self._groups
            if group.name == segment.lower().replace("-", "")
            for statement in group.statements
            if statement.source_id != cited.id
        ]

    def _find_audience(self, segment: str, cited: PageText, reason: str) -> tuple[PageText, str]:
        """Find a sentence like "built for developers", if the LLM quoted another one."""
        made_for = re.compile(
            r"\b(?:for|(?:used|trusted|loved) by|helps?|enables?|empowers?)\s+(?:[\w-]+\s+)?"
            + words_pattern(segment)
            # "For enterprise plan queries" is not about enterprises.
            + r"(?=[.,;:!?)]|$|\s+(?:and|or|who|that|to|with|in|of|on|at|across|\w+ing)\b)",
            re.IGNORECASE,
        )
        for page in (cited, *(other for other in self._pages.values() if other is not cited)):
            for text in page.statements():
                for sentence in sentences(text):
                    if (
                        made_for.search(sentence)
                        and len(sentence) <= MAX_QUOTE_CHARS
                        and not OWN_STAFF.search(sentence)
                        and not PAPERWORK.search(sentence)
                        and not is_customer_story(sentence, self._brand)
                    ):
                        return page, sentence
        raise NotConfirmed(reason)

    # --- Contacts --------------------------------------------------------------

    def _contact(self, claim: ContactClaim, page: PageText, quote: str) -> ContactPoint:
        """Accept only addresses that the program itself found on the pages."""
        email = claim.email.strip().lower()
        if email not in {mention.email for mention in self._document.emails}:
            raise NotConfirmed("the address was not found on any page")
        if self._domain_of(email) is None:
            raise NotConfirmed("the address belongs to another organisation")
        if email not in {found.strip(".-").lower() for found in EMAIL.findall(quote)}:
            raise NotConfirmed("the quotation does not contain the address")
        return self._contact_point(email, Evidence(source_url=page.url, quote=quote))

    def _domain_of(self, email: str) -> ContactDomain | None:
        """Judge an address by everything that the website says about it."""
        on_pages = (m for p in self._document.pages if not p.found_by_search for m in p.emails)
        mentions = (m for m in (*self._document.emails, *on_pages) if m.email == email)
        return judge_address(mentions, self._domain)

    def _contact_point(self, email: str, evidence: Evidence) -> ContactPoint:
        domain = self._domain_of(email)
        return ContactPoint(
            email=email,
            domain=None if domain is ContactDomain.COMPANY else domain,
            evidence=[evidence],
        )

    def _complete(self, contacts: list[ContactPoint]) -> list[ContactPoint]:
        """Add the company's addresses that the LLM left out.

        They were read from the pages by the program, so no claim is needed.
        """
        known = {contact.email for contact in contacts}
        pages = {page.url: page for page in self._pages.values()}
        missing = [
            self._contact_point(
                mention.email,
                Evidence(
                    source_url=mention.source_url,
                    quote=_line_with(mention, pages.get(mention.source_url)),
                ),
            )
            for mention in self._document.emails
            if mention.email not in known and self._domain_of(mention.email)
        ]
        self._report.added_by_program = len(missing)
        return contacts + missing

    # --- Leadership ------------------------------------------------------------

    def _leader(self, claim: LeaderClaim, page: PageText, quote: str) -> TeamMember:
        """Find proof that the person works here, on the cited page or another one.

        The evidence is the page's own statement, rather than whatever was quoted.
        """
        name, role = plain(claim.name), plain(claim.role)
        others = [other for other in self._pages.values() if other is not page]
        reason: NotConfirmed | None = None
        for candidate in (page, *others):
            try:
                statement = find_statement(name, role, candidate, self._brand)
            except NotConfirmed as exc:
                reason = reason or exc  # The cited page's reason says the most.
                continue
            return TeamMember.with_profile(
                self._profile_of(name, claim),
                name=name,
                role=statement.role,
                evidence=[
                    Evidence(source_url=candidate.url, quote=text[:MAX_QUOTE_CHARS])
                    for text in statement.quotes
                ],
            )
        raise reason or NotConfirmed("there are no pages")

    def _profile_of(self, name: str, claim: LeaderClaim) -> ProfileRecord | None:
        """Return the LinkedIn profile whose link stands next to the person's name.

        The LLM's choice is only compared with it, because a profile found somewhere
        on the site may well be another person's. If the website links none, a search
        result will do that names this person and the company, see ``app.leads``.
        """
        matches = [m for m in self._document.linkedin_profiles if _names(m, name)]
        record = None
        if len(matches) == 1:
            record = ProfileRecord(
                name=name,
                linkedin_url=matches[0].url,
                origin=ProfileOrigin.COMPANY_WEBSITE,
                source_url=matches[0].source_url,
            )
        elif not matches and (navigation := self._document.navigation):
            if result := find_profile(name, navigation.search_results, self._brand):
                record = ProfileRecord(
                    name=name,
                    linkedin_url=result.url,
                    origin=ProfileOrigin.SEARCH_RESULT,
                    source_url=None,
                    search_query=result.query,
                    search_result_title=result.title,
                )
        profile = str(record.linkedin_url) if record else None
        if record and record not in self._report.profiles:
            self._report.profiles.append(record)
        if claim.linkedin_url and claim.linkedin_url.strip() != profile:
            self._reject("leadership", f"{name}: LinkedIn profile", "not linked to this person")
        return record


def _line_with(mention: EmailMention, page: PageText | None) -> str:
    """Return the page's line with an address.

    An address in a page's footer is not part of its text. The words around it, as
    recorded when the page was read, are used then.
    """
    for block in page.blocks if page else []:
        if mention.email in block.text.lower():
            return block.text[:MAX_QUOTE_CHARS]
    return mention.context


def _names(mention: ProfileMention, name: str) -> bool:
    """Tell whether the text around a LinkedIn link starts with, or is about, a person."""
    return fingerprint(name) in fingerprint(mention.context)


# --- Words -------------------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_DESCRIPTION = re.compile(
    r"\b(that|who|which|whose|with|for|from|to|in|of|on|at|\w{3,}ing)\b", re.IGNORECASE
)
_STOP_WORDS = frozenset(
    "a an and are as at be by can for from has have in into is it its of on or that the their"
    " them they this to who whose which with without you your our we us own any all more most"
    " such than while also through across using use used uses".split()
)
# Words that do not say who someone is. On their own they do not make a segment.
_GENERAL_WORDS = frozenset(
    "team user customer client people person company business organization organisation group"
    " everyone anyone professional provider different various many other"
    " leader leading industry brand world top best fast growing size kind type".split()
)


def _stem(word: str) -> str:
    """Reduce a word so that "developers", "developing" and "development" are equal."""
    word = re.sub(r"['’]s$", "", word.lower())
    if word.endswith("ies"):
        word = f"{word[:-3]}y"
    word = word.rstrip("s") if len(word) > 3 or word == "apis" else word
    return word[:5]


def _stems(text: str) -> set[str]:
    words = re.findall(r"[^\W_]+(?:['’]s)?", text.lower())
    return {_stem(word) for word in words if word not in _STOP_WORDS}


_GENERAL_STEMS = {_stem(word) for word in _GENERAL_WORDS}


def _key_stems(text: str) -> set[str]:
    return _stems(text) - _GENERAL_STEMS


def _distinct_groups(segments: Iterable[AudienceSegment]) -> list[AudienceSegment]:
    """Make one segment of those that name the same group, with the evidence of all.

    The shortest name is kept. "Developers who build APIs" adds nothing to "Developers", so
    it is dropped as well.
    """
    same: dict[Hashable, list[AudienceSegment]] = {}
    for item in segments:
        same.setdefault(group_key(item.segment), []).append(item)
    distinct = [_as_one(min(items, key=_words_in_name), items) for items in same.values()]
    result = []
    for item in distinct:
        if any(only_describes(item.segment, other.segment) for other in distinct):
            continue
        described = [other for other in distinct if only_describes(other.segment, item.segment)]
        result.append(_as_one(item, described))
    return result


def _entry_names(names: Iterable[str]) -> dict[str, str]:
    """Return for each group the name of the segment that ``_distinct_groups`` makes of it."""
    same: dict[Hashable, list[str]] = {}
    for name in names:
        same.setdefault(group_key(name), []).append(name)
    shortest = {
        name: min(group, key=lambda n: len(n.split())) for group in same.values() for name in group
    }

    def entry(name: str) -> str:
        broader = [other for other in shortest.values() if only_describes(name, other)]
        return entry(min(broader, key=len)) if broader else name

    return {name: entry(kept) for name, kept in shortest.items()}


def _words_in_name(item: AudienceSegment) -> int:
    return len(item.segment.split())


def _as_one(kept: AudienceSegment, others: Iterable[AudienceSegment]) -> AudienceSegment:
    """Add the evidence of the others, where it names the group that is kept.

    A shorter quotation of the same sentence is left out.
    """
    evidence = list(kept.evidence)
    for new in (item for other in others for item in other.evidence):
        is_known = any(
            new.source_url == old.source_url and new.quote in old.quote for old in evidence
        )
        if not is_known and _says_all_of(kept.segment, new.quote):
            evidence.append(new)
    return kept.model_copy(update={"evidence": evidence[:MAX_SEGMENT_EVIDENCE]})


def _distinct_people(members: Iterable[TeamMember]) -> list[TeamMember]:
    return _distinct(members, _person_key)


# What makes two facts of a section the same claim.


def _sentence_key(part: OverviewSentence) -> str:
    return _normalised(part[0])


def _joined(first: OverviewSentence, second: OverviewSentence) -> CompanyOverview:
    return CompanyOverview(
        summary=f"{first[0]} {second[0]}",
        evidence=_distinct([*first[1], *second[1]], lambda evidence: evidence.quote),
    )


def _best_overview(
    overviews: Iterable[CompanyOverview | None],
    said: Sequence[OverviewSentence],
    slogans: Sequence[str],
) -> CompanyOverview | None:
    """Return the first overview without a problem, or else the first one.

    If one answer has only a good first sentence and another only a good second one, the two
    make an overview together. Every sentence has been confirmed on its own.
    """
    known = [overview for overview in overviews if overview]
    first = [part for part in said if not _GOES_ON.match(part[0])]
    second = [part for part in said if _GOES_ON.match(part[0])]
    for pair in product(first, second):
        with suppress(ValidationError):
            known.append(_joined(*pair))
    better = (overview for overview in known if not _overview_problem(overview, said, slogans))
    return next(better, known[0] if known else None)


def _overview_problem(
    overview: CompanyOverview, said: Iterable[OverviewSentence], slogans: Iterable[str]
) -> str | None:
    """Say why the second sentence should be a better one, or return None.

    This never makes a sentence false, so it is no reason to do without an overview.
    """
    texts = {text for text, _ in said}
    parts = ((overview.summary.removesuffix(f" {second}"), second) for second in texts)
    first, second = next((pair for pair in parts if pair[0] in texts), ("", ""))
    if first and _repeats(first, second):
        return "The second company_overview sentence only repeats the first."
    offered = _COMPANY_DOES.search(second)
    if offered and any(
        _names_same_thing(offered["what"], told["what"])
        for slogan in slogans
        for told in _INSTRUCTION.finditer(slogan)
    ):
        return (
            "The second company_overview sentence says that the company offers what "
            "its customers make with the product."
        )
    if {_stem(verb) for verb in _BY_DOING.findall(second)} & _stems(first):
        return (
            "The second company_overview sentence says that the company does what its "
            "customers do with the product."
        )
    return None


def _repeats(first: str, second: str) -> bool:
    """Tell whether at most half of what the second sentence says is new.

    "Acme is a platform for clinics. It provides a platform built for clinics." tells one
    thing twice. Naming the platform again is fine if the sentence goes on to say more.
    """
    words = _key_stems(second)
    return 2 * len(words - _key_stems(first)) <= len(words)


def _with_the_right_actor(sentence: str, quote: str) -> str:
    """Correct a sentence that has the company do what the quotation tells customers to do.

    "Build apps with a database" does not mean that Acme offers or builds apps. The correction
    is "It lets customers build apps with a database", in the words of the two.
    """
    for told in _INSTRUCTION.finditer(quote):
        for claimed in _COMPANY_DOES.finditer(sentence):
            if claimed["who"] and _SOMEONE_ELSE.search(sentence[: claimed.start()]):
                continue  # "A platform for every team that builds apps" is right.
            if _is_same_thing(claimed["what"], told["what"]):
                who = f"{claimed['who']} " if claimed["who"] else ""
                does = f"{who}lets customers {told['actions'].lower()} {claimed['what']}"
                return sentence[: claimed.start()] + does
    return sentence


def _names_same_thing(offered: str, told: str) -> bool:
    """Tell whether "production apps at high speed" is one of "AI workflows, apps & agents".

    The words before the noun can differ, so this is a reason to ask, and not to correct.
    """
    name = _NAME_ENDS.split(f" {offered.lower()}", maxsplit=1)[0].split(",")[0].strip()
    told = re.split(r" (?:with|for|in|on|using|that)\b", told.lower(), maxsplit=1)[0]
    things = re.split(r",| & | and ", told)
    nouns = {_stem(words[-1]) for thing in things if (words := _WORDS.findall(thing))}
    return bool(name) and name not in _TOO_GENERAL and _stem(_WORDS.findall(name)[-1]) in nouns


def _is_same_thing(claimed: str, told: str) -> bool:
    """Tell whether "apps with a database" and "powerful, custom apps in minutes" are both apps."""

    def words(name: str) -> list[str]:
        return [_stem(word) for word in _WORDS.findall(name) if not _HOW.fullmatch(word)]

    claimed, told = (
        _NAME_ENDS.split(f" {text.lower()}", maxsplit=1)[0].strip() for text in (claimed, told)
    )
    same = words(claimed.split(",")[0])
    if not same or claimed in _TOO_GENERAL:
        return False
    # A comma can stand before another thing, or between two adjectives.
    return any(words(name)[-len(same) :] == same for name in (told, told.split(",")[0]))


def _segment_key(item: AudienceSegment) -> str:
    return item.segment  # ``_entry_names`` finds the other names of the same group.


def _contact_key(contact: ContactPoint) -> str:
    return contact.email


def _person_key(member: TeamMember) -> str:
    return fingerprint(member.name)


def _normalised(text: str) -> str:
    """Leave out what does not change a statement: capitals and the full stop."""
    return plain(text).lower().rstrip(".!? ")


def _split_groups(claim: AudienceClaim) -> list[AudienceClaim]:
    """Make one claim for each group that a segment names.

    Handles "developers, designers, and QA teams" and "from startups to enterprises".
    "Teams that need speed, scale and support" is one group, so descriptions are kept.
    """
    segment = plain(claim.segment)
    span = re.search(r"(.+) to (.+)", segment.removeprefix("from ").removeprefix("From "))
    if span and f"from {span[0]}".lower() in plain(claim.quote).lower():
        names = [span[1], span[2]]
    elif "," in segment and not _DESCRIPTION.search(segment):
        names = [re.sub(r"^(and|or) ", "", name.strip()) for name in segment.split(",")]
    else:
        return [claim]
    return [claim.model_copy(update={"segment": name}) for name in names if name]


def _support(stems: set[str], quote: str) -> float:
    """Return the share of the words that are in the quotation."""
    return len(stems & _stems(quote)) / len(stems) if stems else 0.0


def _says_all_of(segment: str, quote: str) -> bool:
    """Tell whether a quotation has every word that says who the group is."""
    general = {word for word in words_of(segment) if not _key_stems(word)}
    return words_of(segment) - general <= words_of(quote)


# How a second overview sentence starts. It cannot stand alone.
_GOES_ON = re.compile(r"It\b")
# What a website tells its visitors to do with the product. "Get", "try" or "explore" are not
# here, because what one gets is what the company offers.
_ACTIONS = (
    r"(?:automate|build|code|create|deploy|design|develop|launch|make|manage|monitor|optimi[sz]e"
    r"|plan|prototype|publish|run|scale|schedule|send|ship|test|track|write)"
)
_AND = r"(?:,? (?:and|&) |, )"
_INSTRUCTION = re.compile(
    rf"(?:^|[.:!?|–—] )(?P<actions>{_ACTIONS}(?:{_AND}{_ACTIONS})*) (?P<what>[^.!?|]+)",
    re.IGNORECASE,
)
_COMPANY_DOES = re.compile(
    rf"\b(?:(?<=^It )(?P<it>offers|provides)|(?P<who>that|which) {_ACTIONS}e?s"
    rf"(?:{_AND}{_ACTIONS}e?s)*) (?P<what>.+)"
)
_SOMEONE_ELSE = re.compile(r"\b(?:for|by|of|with|helps|lets|gives)\b")
_BY_DOING = re.compile(r"\bby (\w+ing)\b")
_NAME_ENDS = re.compile(
    r"[.:;|–—]| (?:and|at|by|for|from|in|into|on|or|that|to|using|which|with|without)\b| &"
)
_WORDS = re.compile(r"[\w'’-]+")
# "It offers tools" can be true although customers "build internal tools" with them.
_TOO_GENERAL = frozenset(["tools", "software", "solutions", "features", "products", "services"])
_HOW = re.compile(r"an?|the|your|better|faster|online|together|\w+ly")  # "Apps faster" are apps.

_USED_BY = r"(?:used|trusted|loved|chosen) by"
_HELPS = r"(?:for|helps?|enables?|empowers?|gives?|lets?|allows?)"
_MADE_FOR = rf"(?:{_USED_BY}|{_HELPS})"
# What stands before a group that is only said to use the product, or that is counted:
# "trusted by startups and", "over 50 million".
_WHO_USES_IT = re.compile(
    rf"\b{_USED_BY}\s+(?:(?!{_HELPS}\b)\S+\s+)*$"
    r"|\b(?:\d[\d.,]*(?:k|m|bn?)?\+?|hundreds|thousands|millions|billions)\s+"
    r"(?:(?:thousand|million|billion|of|\w+ and)\s+)*$",
    re.IGNORECASE,
)
_GROUPS = (
    r"(?:teams|companies|businesses|organi[sz]ations|firms|providers|professionals|departments"
    r"|institutions|customers|leaders|managers)"
)
# Up to four words, so that "for creative teams and design teams" names both.
_OTHERS = r"(?:(?!(?:to|that|which|from|with)\b)[\w'’&/-]+,?\s+){0,4}?"
# "For enterprise plan queries" is not about enterprises.
_END = (
    r"(?=\s*(?:$|[|.,;:!?)–—]|(?:and|or|who|that|to|with|in|of|on|at|across|everywhere|choose|use"
    r"|trust|rely)\b))"
)


def _name_pattern(segment: str) -> str:
    """Match a name in the singular and the plural."""
    *before, last = WORD.findall(segment)
    forms = "|".join(re.escape(form) for form in (last, other_number(last)))
    return r"[\s-]+".join([*map(re.escape, before), f"(?:{forms})"])


def _customer_patterns(segment: str, brand: str) -> list[re.Pattern[str]]:
    """Return what a line must look like to name a segment as customers, the clearest first."""
    *before, last = WORD.findall(segment)
    name = _name_pattern(segment)
    if names_people(segment):
        # In "gives teams enterprise hosting", the singular describes a thing.
        plural = last if words_of(last) != {last.lower()} else other_number(last)
        many = r"[\s-]+".join(map(re.escape, [*before, plural]))
        patterns = [
            rf"\b{_MADE_FOR}\s+{_OTHERS}(?P<group>{name}){_END}",
            rf"\b(?P<group>{name})\s+(?:who|choose|use|rely on|trust|love|prefer)\b",
            rf"\b(?:gives?|lets?|helps?|empowers?|enables?)\s+{_OTHERS}(?P<group>{many})\s",
            rf"\b{_MADE_FOR}\s+{_OTHERS}(?P<group>{many})\s+\w+ing\b",
        ]
    else:
        # A field, such as "financial services", needs the people or companies in it.
        members = rf"(?P<group>{name}(?:\s+\w+)?\s+{_GROUPS})"
        patterns = [
            rf"\b{_MADE_FOR}\s+{_OTHERS}{members}\b",
            rf"\b{members}\s+(?:who|choose|use|rely on|trust|love|prefer)\b",
        ]
        if is_industry(segment):
            patterns.append(rf"\bfor\s+(?P<group>{name}){_END}")
        if words_of(last) != {last.lower()}:  # "Acme for Marketplaces"
            patterns.append(rf"^(?:{brand})(?: is)? for (?P<group>{name}){_END}")
    if names_people(segment) or is_industry(segment):
        patterns.append(rf"^(?P<group>{name}) solutions\b")  # "Product leader solutions"
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


def _distinct(items: Iterable[F], key: Callable[[F], Hashable]) -> list[F]:
    """Keep the first of the items that have the same key."""
    first: dict[Hashable, F] = {}
    for item in items:
        first.setdefault(key(item), item)
    return list(first.values())


# --- Confidence --------------------------------------------------------------

SECTION_WEIGHTS = {
    "company_overview": 0.35,
    "target_audience": 0.25,
    "leadership": 0.25,
    "contact_points": 0.15,
}
# Looking and finding nothing is worth more than not being able to look.
STATUS_VALUES = {
    SectionStatus.FOUND: 1.0,
    SectionStatus.NOT_FOUND: 0.5,
    SectionStatus.FAILED: 0.0,
}
ENOUGH_SOURCES = 3


def score_confidence(
    report: ValidationReport,
    statuses: dict[str, SectionStatus],
    crawl: CrawlMetadata,
    readable_pages: int,
    candidate_coverage: float | None = None,
) -> tuple[float, ConfidenceBasis]:
    """Calculate how far a profile can be relied on, from 0 to 1.

    Every input is measured by the program; the LLM has no say in it::

        score = field_coverage
                x (evidence_coverage + validation_pass_rate) / 2
                x (0.65 + 0.15 x source_coverage + 0.15 x crawl_coverage)
                x (0.7 + 0.3 x candidate_coverage)

    * ``field_coverage`` is the weighted share of sections that were found. A section
      that is not on the website counts half, a failed one nothing.
    * ``evidence_coverage`` is the share of claims whose quotation is on the cited page.
    * ``validation_pass_rate`` is the share of claims that passed every check. In both, a
      claim that the LLM repeats counts once. Rejected claims about optional pages are
      left out of the pass rate: such a page can turn out to be about no group at all.
    * ``source_coverage`` is the number of pages cited, out of three.
    * ``crawl_coverage`` is the share of visited pages that loaded, without optional ones.

    * ``candidate_coverage`` is the share of the people and user groups that the program
      recognised on the pages, and that the profile has. See ``app.candidates``. If it
      recognised none, there is nothing to compare with, and the factor is 1.

    The parts are multiplied, so a strong one cannot make up for a weak one. They keep
    apart what can go wrong: information that the website does not have lowers the first
    factor, unsupported claims the second, and overlooked information the last. A
    profile without any confirmed fact scores 0. The highest score is 0.95, because
    automatic checks cannot prove that every nuance is right.
    """
    facts = report.facts
    overview = [facts.company_overview] if facts.company_overview else []
    confirmed = [*overview, *facts.target_audience, *facts.contact_points, *facts.leadership]
    cited = {evidence.source_url for fact in confirmed for evidence in fact.evidence}
    # Addresses that the program found itself count like any other confirmed claim.
    claims = report.claims + report.added_by_program

    def share(part: float, whole: float) -> float:
        return round(min(part / whole, 1.0), 2) if whole else 0.0

    basis = ConfidenceBasis(
        evidence_coverage=share(report.quotations_verified + report.added_by_program, claims),
        validation_pass_rate=share(
            report.claims_supported + report.added_by_program, claims - report.rejected_optional
        ),
        field_coverage=round(
            sum(SECTION_WEIGHTS[name] * STATUS_VALUES[status] for name, status in statuses.items()),
            2,
        ),
        source_coverage=share(len(cited), min(ENOUGH_SOURCES, readable_pages)),
        crawl_coverage=share(*crawl.required_pages),
        candidate_coverage=candidate_coverage,
    )
    return calculate_score(basis) if confirmed else 0.0, basis


def calculate_score(basis: ConfidenceBasis) -> float:
    """Apply the formula of ``score_confidence`` to the published measurements."""
    support = (basis.evidence_coverage + basis.validation_pass_rate) / 2
    breadth = 0.65 + 0.15 * (basis.source_coverage or 0) + 0.15 * (basis.crawl_coverage or 0)
    recall = 1.0 if basis.candidate_coverage is None else 0.7 + 0.3 * basis.candidate_coverage
    return round((basis.field_coverage or 0) * support * breadth * recall, 2)
