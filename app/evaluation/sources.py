"""What the companies' pages really say, as far as it was looked up.

``app.evaluation.capture`` searches the official pages for the quotations of the profiles
and of the gold facts. It saves what it finds, and not the pages themselves. That is
enough to check every quotation without a network.
"""

import re
import unicodedata
from collections.abc import Collection, Iterable
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import Field, HttpUrl

from app.evaluation.dataset import (
    BenchmarkError,
    FactCategory,
    GoldDataset,
    GoldFact,
    parse_model,
    read_json,
)
from app.evaluation.normalize import email_key, profile_key, url_key
from app.evaluation.phrases import contains_phrase
from app.schemas import StrictModel


class Place(StrEnum):
    TEXT = "text"
    TITLE = "title"  # Only shown in the tab of the browser.
    DESCRIPTION = "description"  # Only in the page's source, for search engines.


class Quotation(StrictModel):
    text: str = Field(description="In the spelling of the page.")
    place: Place


class CapturedLink(StrictModel):
    text: str
    url: str


class CapturedPage(StrictModel):
    """What was found on an official page on a certain day."""

    url: HttpUrl
    captured_on: date
    looked_for: str = Field(description="Key of the search; another one needs a new search.")
    quotations: list[Quotation] = Field(description="On the page word for word.")
    not_found: list[str] = Field(description="Quotations that are nowhere on the page.")
    mentions: list[str] = Field(
        description="Labels or sentences that name gold facts from pages that were not visited."
    )
    links: list[CapturedLink] = Field(
        description="To email addresses and LinkedIn profiles that a gold fact or profile names."
    )


class CapturedSite(StrictModel):
    company_domain: str
    pages: list[CapturedPage]


class QuoteStatus(StrEnum):
    EXACT = "exact"
    NOT_FOUND = "not_found"
    NOT_CHECKED = "not_checked"  # Nobody has looked for it on this page yet.


class Sources:
    """What was found on the pages, by their address."""

    def __init__(self, pages: Iterable[CapturedPage] = ()) -> None:
        self._pages = {url_key(str(page.url)): page for page in pages}

    @classmethod
    def load(cls, folder: Path) -> "Sources":
        """Read what was found on the pages of all companies.

        Raises:
            BenchmarkError: If there are none, or a file is not valid.
        """
        files = sorted(folder.glob("*.json"))
        if not files:
            raise BenchmarkError(f"there are no saved quotations in {folder.name}")
        sites = [parse_model(CapturedSite, read_json(file), file) for file in files]
        return cls(page for site in sites for page in site.pages)

    def page(self, url: str) -> CapturedPage | None:
        return self._pages.get(url_key(url))

    def pages(self) -> list[CapturedPage]:
        return list(self._pages.values())

    def quote_status(self, url: str, quote: str) -> QuoteStatus:
        """Tell whether a quotation is on the page that it is said to come from."""
        page, wanted = self.page(url), squeeze(quote)
        if page and wanted and any(wanted in squeeze(found.text) for found in page.quotations):
            return QuoteStatus.EXACT
        if page and wanted in map(squeeze, page.not_found):
            return QuoteStatus.NOT_FOUND
        return QuoteStatus.NOT_CHECKED

    def any_states(self, fact: GoldFact, visited: Collection[str]) -> bool:
        """Tell whether something found on one of the pages, given by their keys, has a fact."""
        return any(
            states(text, page.links, fact)
            for key, page in self._pages.items()
            if key in visited
            # The empty text is for facts that only a link has.
            for text in ("", *(found.text for found in page.quotations), *page.mentions)
        )


def squeeze(text: str) -> str:
    """Remove white space and invisible characters, and change nothing else.

    HTML does not say reliably where a space is visible, so it cannot be compared.
    """
    return "".join(
        char for char in text if not char.isspace() and unicodedata.category(char) != "Cf"
    )


def contains_address(text: str, address: str) -> bool:
    """Look for a whole email address, and not for a part of a longer one."""
    pattern = rf"(?<![\w.+-]){re.escape(email_key(address))}(?!\.?[\w-])"
    return re.search(pattern, text.casefold()) is not None


def states(text: str, links: Iterable[CapturedLink], fact: GoldFact) -> bool:
    """Tell whether a text, or a link of the same page, contains a gold fact."""
    value = fact.value or ""
    match fact.category:
        case FactCategory.EMAIL:
            return any(contains_address(part, value) for part in (text, *(k.url for k in links)))
        case FactCategory.LINKEDIN:
            return any(profile_key(link.url) == profile_key(value) for link in links)
        case FactCategory.TITLE if not contains_phrase(text, fact.person or ""):
            return False
    return any(contains_phrase(text, wording) for wording in fact.accepted)


def unproven_facts(dataset: GoldDataset, sources: Sources) -> list[str]:
    """Return what is wrong with the evidence of the verified facts, one line for each.

    This guards the gold dataset: a verified fact has to be quoted word for word, and the
    quotation, or a link of the same page, has to contain the fact.
    """
    return [
        f"{fact.id}: {problem}"
        for fact in dataset.facts
        if fact.is_verified and (problem := _gold_problem(fact, sources))
    ]


def _gold_problem(fact: GoldFact, sources: Sources) -> str | None:
    url, quote = str(fact.source_url), fact.quote or ""
    page, status = sources.page(url), sources.quote_status(url, quote)
    if page is None or status is QuoteStatus.NOT_CHECKED:
        return "its quotation was not looked up yet; run python -m app.evaluation.capture"
    if status is QuoteStatus.NOT_FOUND:
        return "its quotation is not on the page"
    if not states(quote, page.links, fact):
        return "its quotation does not contain the fact"
    return None
