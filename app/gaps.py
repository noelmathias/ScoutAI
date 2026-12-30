"""Measuring what is still missing about a company while its website is being crawled.

The crawler has no LLM: the browser and a local model together need too much memory. It
does not need one either. The patterns that point the LLM to people, user groups and
definitions later (see ``app.candidates``) can already tell, for each page, whether it has
what a profile needs.

What is recognised here only steers the crawler. Nothing of it is put into the profile.
"""

from collections.abc import Sequence

from app.candidates import Person, find_groups, find_leaders, find_people
from app.contacts import judge_address
from app.highlights import find_highlights
from app.leadership import is_top_role
from app.leads import find_profile, without_known
from app.pagetext import PageText, Source
from app.passages import fingerprint
from app.schemas import InformationNeed, PageDocument, SearchResult
from app.urls import brand_pattern

# With fewer, it is worth looking further. Reaching them does not prove completeness.
ENOUGH_LEADERS = 3
ENOUGH_GROUPS = 3
ENOUGH_ADDRESSES = 3


class Findings:
    """What the program recognises on a company's pages, without the LLM."""

    def __init__(self, domain: str) -> None:
        self._domain = domain
        self._brand = brand_pattern(domain)
        self._pages: list[PageText] = []
        self._linked_names: list[str] = []  # The texts around links to LinkedIn profiles.
        self.leaders: dict[str, Person] = {}
        self.emails: list[str] = []
        self.groups: list[str] = []
        self.has_definition = False

    def add(self, document: PageDocument) -> list[str]:
        """Take in a page, and return what it added in words.

        A page that a search has found is read for the company's leaders only.
        """
        if document.found_by_search:
            return self._add_leaders(document)
        page = PageText(Source(f"S{len(self._pages) + 1}", document))
        pages = [*self._pages, page]
        people = {person.name: person for person in find_people([page], self._brand)}
        leaders = {name: people[name] for name in without_known(people, self.leaders)}
        addresses = dict.fromkeys(mention.email for mention in document.emails)
        emails = [
            email
            for email in addresses
            if email not in self.emails
            and judge_address((m for m in document.emails if m.email == email), self._domain)
        ]
        # A group may need a second page to count, so all pages are searched again.
        groups = [group.name for group in find_groups(pages, self._brand)]
        definitions, _ = find_highlights(pages, self._brand)

        need = InformationNeed
        news = [
            *([f"{need.COMPANY_OVERVIEW}"] if definitions and not self.has_definition else []),
            *(f"{need.TARGET_AUDIENCE}: {name}" for name in groups if name not in self.groups),
            *(f"{need.CONTACT_POINTS}: {email}" for email in emails),
            *(f"{need.LEADERSHIP}: {p.name}, {p.role}" for p in leaders.values()),
        ]
        # Only now, so that a page that cannot be read does not leave half of its findings.
        self._pages = pages
        self._linked_names += [fingerprint(m.context) for m in document.linkedin_profiles]
        self.leaders |= leaders
        self.emails += emails
        self.groups = groups
        self.has_definition = bool(definitions)
        return news

    def _add_leaders(self, document: PageDocument) -> list[str]:
        people = find_leaders([Source("S1", document)], self._brand)
        found = {person.name: person for person in people}
        leaders = {name: found[name] for name in without_known(found, self.leaders)}
        self._linked_names += [fingerprint(m.context) for m in document.linkedin_profiles]
        self.leaders |= leaders
        return [f"{InformationNeed.LEADERSHIP}: {p.name}, {p.role}" for p in leaders.values()]

    def leaders_without_profile(self, results: Sequence[SearchResult]) -> list[str]:
        """Return the leaders whose LinkedIn profile neither the website nor a search gave.

        Founders and chief officers come first, because the number of searches is limited.
        """
        names = sorted(self.leaders, key=lambda name: not is_top_role(self.leaders[name].role))
        return [
            name
            for name in names
            if not any(fingerprint(name) in text for text in self._linked_names)
            and not find_profile(name, results, self._brand)
        ]

    def missing(self, results: Sequence[SearchResult]) -> list[InformationNeed]:
        """Return the needs of which less was found than the crawler looks for."""
        gaps = {
            InformationNeed.COMPANY_OVERVIEW: not self.has_definition,
            InformationNeed.TARGET_AUDIENCE: len(self.groups) < ENOUGH_GROUPS,
            InformationNeed.CONTACT_POINTS: len(self.emails) < ENOUGH_ADDRESSES,
            InformationNeed.LEADERSHIP: len(self.leaders) < ENOUGH_LEADERS,
            InformationNeed.LINKEDIN_PROFILES: bool(self.leaders_without_profile(results)),
        }
        return [need for need, is_missing in gaps.items() if is_missing]
