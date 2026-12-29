"""Finding the people and user groups that a complete profile should contain.

The program searches all prepared pages before the LLM is asked. Its candidates serve
three purposes: they are pointed out in the prompt, they tell what an answer has left
out, and their share in the finished profile is part of the confidence score.

A candidate is not a fact. It gets into a profile only if the LLM claims it, with a
quotation that ``app.validator`` confirms. The search uses general patterns and knows
no company or person by name.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from app.highlights import Highlight, find_highlights, groups_named_as_users
from app.leadership import (
    MAX_CARD_LINE_WORDS,
    TITLE_WORDS,
    NotConfirmed,
    Statement,
    find_statement,
    is_leading_role,
    is_person_name,
)
from app.pagetext import PageText, Source, sentences
from app.schemas import ExtractedFacts

MAX_PEOPLE = 8
MAX_NAME_WORDS = 4
MAX_SENTENCE_CHARS = 500
MAX_TRIES = 500  # Names with titles per page, so that no page can stall the search.
MIN_GROUP_PAGES = 2  # One mention may be about something else, such as an event.

# Every job title contains one of these.
_JOBS = frozenset(
    "ceo cto cfo coo cmo cpo cro cio ciso cso chief founder cofounder president vp svp evp"
    " director head manager counsel officer chair chairman chairwoman chairperson lead principal"
    " partner architect engineer designer scientist secretary treasurer controller recruiter"
    " advocate evangelist representative".split()
)
_TITLE_VOCABULARY = TITLE_WORDS | _JOBS | frozenset(
    "assistant associate acting regional group solutions support account accounts program project"
    " research software hardware infrastructure platform cloud web field talent human resources hr"
    " compliance privacy risk quality partnerships corporate affairs public media press content"
    " brand community relations investor machine learning science cybersecurity".split()
)
_WORD = rf"(?:{'|'.join(sorted(map(re.escape, _TITLE_VOCABULARY), key=len, reverse=True))})"
# As long as possible, so that "Vice President of Sales" is not cut to "President".
_TITLE = re.compile(
    rf"(?<![\w-]){_WORD}(?:(?:\s?[/&,-]\s?|\s+(?:(?:and|of|for)\s+)?){_WORD})*(?![\w-])",
    re.IGNORECASE,
)
# Around names in headlines: "Acme Appoints Industry Veteran Jane Doe".
_IN_HEADLINES = frozenset(
    "veteran expert leader industry appoints appointed names named announces announced hires"
    " hired promotes promoted welcomes welcomed joins joined adds taps".split()
)
# Capitalised at the beginning of a sentence, but not part of a name.
_NOT_IN_NAMES = frozenset(
    "the a an our in when then while meet attn and with by from contact as at for to is after"
    " before today yesterday since both also dear ask email call hello hi about recently"
    " welcome welcoming introducing".split()
)


@dataclass(frozen=True, slots=True)
class Person:
    """Someone whom a page gives a job title at the company."""

    name: str
    role: str
    source_id: str
    heading: str  # The nearest one above, or nothing.
    quote: str


@dataclass(frozen=True, slots=True)
class Group:
    """Users of the product, such as "developers", with one statement from each page."""

    name: str
    statements: tuple[Highlight, ...]

    def is_named_in(self, segment: str) -> bool:
        stem = re.sub(r"(ie)?s$", "", self.name.replace("-", ""))
        return re.search(rf"\b{stem}", segment.lower().replace("-", "")) is not None


@dataclass(frozen=True, slots=True)
class Candidates:
    people: tuple[Person, ...] = ()
    groups: tuple[Group, ...] = ()

    def missing_people(self, facts: ExtractedFacts) -> list[Person]:
        names = [member.name for member in facts.leadership]
        return [p for p in self.people if not any(_same_person(p.name, name) for name in names)]

    def missing_groups(self, facts: ExtractedFacts) -> list[Group]:
        segments = [item.segment for item in facts.target_audience]
        return [g for g in self.groups if not any(map(g.is_named_in, segments))]

    def coverage(self, facts: ExtractedFacts) -> float | None:
        """Return how much of what the program recognised is in the profile.

        This is the average of both sections, so that many groups cannot hide a missing
        person. Without candidates there is nothing to compare with.
        """
        parts = [
            1 - len(missing) / len(candidates)
            for missing, candidates in (
                (self.missing_people(facts), self.people),
                (self.missing_groups(facts), self.groups),
            )
            if candidates
        ]
        return round(sum(parts) / len(parts), 2) if parts else None


def find_candidates(sources: Sequence[Source], brand: str) -> Candidates:
    """Search all pages. ``brand`` is the pattern for the company's name."""
    pages = [PageText(source) for source in sources]
    return Candidates(tuple(find_people(pages, brand)), tuple(find_groups(pages, brand)))


# --- People ------------------------------------------------------------------


def find_people(pages: Sequence[PageText], brand: str) -> list[Person]:
    """Find everybody whom any page clearly calls the company's own.

    ``app.leadership`` decides that, by the rules that claims have to pass as well.
    Customers, investors, partners and people quoted in testimonials are left out here,
    so that the LLM is not tempted to report them.
    """
    people: dict[str, Person] = {}
    for page in pages:
        tried: set[tuple[str, str]] = set()
        for index, text, titles in _places_with_titles(page):
            done: list[str] = []
            # Without the company's name, a part of which could look like a person's.
            for name in _names_in(re.sub(brand, ", ", text, flags=re.IGNORECASE)):
                if any(name in longer for longer in done):
                    continue  # "M. Doe" is only a part of "Jane M. Doe".
                if any(_same_person(name, known) for known in people):
                    done.append(name)
                    continue
                pairs = [(name, title) for title in titles if (name, title) not in tried]
                tried.update(pairs)
                if statement := _first_statement(pairs, page, brand):
                    done.append(name)
                    headings = page.headings_above(index)
                    people[name] = Person(
                        name=name,
                        role=statement.role,
                        source_id=page.id,
                        heading=headings[0] if headings else "",
                        quote=statement.quotes[0],
                    )
            if len(people) >= MAX_PEOPLE:
                return list(people.values())[:MAX_PEOPLE]
            if len(tried) > MAX_TRIES:
                break
    return list(people.values())


def find_leaders(sources: Sequence[Source], brand: str) -> list[Person]:
    """Find the company's leaders on pages that a search has found.

    Such a page is often about an event or a product. An engineer who speaks there works
    for the company, but does not lead it.
    """
    people = find_people([PageText(source) for source in sources], brand)
    return [person for person in people if is_leading_role(person.role)]


def _places_with_titles(page: PageText) -> Iterator[tuple[int, str, list[str]]]:
    """Return the texts that may contain a name, with the job titles in or below them."""
    for index, block in enumerate(page.blocks):
        if len(block.text.split()) <= MAX_CARD_LINE_WORDS:
            card = page.blocks[index : index + 3]  # The title often stands in a line below.
            if titles := _job_titles(" ".join(b.text[:MAX_SENTENCE_CHARS] for b in card)):
                yield index, block.text, titles
            continue
        for sentence in sentences(block.text):
            # Longer ones are lists or debris, and would take long to search.
            if len(sentence) <= MAX_SENTENCE_CHARS and (titles := _job_titles(sentence)):
                yield index, sentence, titles


def _job_titles(text: str) -> list[str]:
    titles = dict.fromkeys(match[0] for match in _TITLE.finditer(text))
    return [t for t in titles if not _JOBS.isdisjoint(re.findall(r"\w+", t.lower()))]


def _first_statement(
    pairs: list[tuple[str, str]], page: PageText, brand: str
) -> Statement | None:
    for name, title in pairs:
        try:
            return find_statement(name, title, page, brand)
        except NotConfirmed:
            continue
    return None


def _names_in(text: str) -> Iterator[str]:
    """Return everything in a text that has the form of a name, the longest first."""
    words = text.split()
    for length in range(MAX_NAME_WORDS, 1, -1):
        for start in range(len(words) - length + 1):
            window = words[start : start + length]
            # Punctuation ends a name, except after initials.
            if any(re.search(r"[^\W\d_]{2,}[.,:;!?)]+$", word) for word in window[:-1]):
                continue
            name = " ".join(window).strip(" .,:;!?()|•\"'“”‘’–—-")
            parts = re.findall(r"[^\W\d_]+", name.lower())
            if (
                name[:1].isupper()
                and is_person_name(name)
                and parts[0] not in _NOT_IN_NAMES
                and _TITLE_VOCABULARY.isdisjoint(parts)
                and _IN_HEADLINES.isdisjoint(parts)
                and len(parts[-1]) > 1  # "Robert F" is cut off.
            ):
                yield re.sub(r"['’]s$", "", name)


def _same_person(name: str, other: str) -> bool:
    """Compare names. One of them may lack a middle name."""
    one, two = (set(re.findall(r"[^\W\d_]+", n.lower())) for n in (name, other))
    return one <= two or two <= one


# --- Groups ------------------------------------------------------------------


def find_groups(pages: Sequence[PageText], brand: str) -> list[Group]:
    """Find the user groups that the website names plainly.

    A group counts if the company names it where it says what the product is, or on two
    different pages. Unspecific words such as "teams" and "companies" do not count.
    """
    definitions, statements = find_highlights(pages, brand, limited=False)
    defining = {h.text for h in definitions}
    found: dict[str, dict[str, Highlight]] = {}
    for highlight in statements:
        for name in groups_named_as_users(highlight.text):
            found.setdefault(name, {}).setdefault(highlight.source_id, highlight)
    return [
        Group(name, tuple(by_page.values()))
        for name, by_page in found.items()
        if len(by_page) >= MIN_GROUP_PAGES or any(h.text in defining for h in by_page.values())
    ]
