"""Looking quotations up on the companies' websites, so that they can be checked offline.

A page is loaded in the same browser as in the crawl, but read without any code of the
extraction. All of its text is searched, including menus and footer, but only in memory.
What is saved is what was looked for: the quotations that the page has, those that it does
not have, and short mentions of gold facts whose own page the crawl did not visit.

    python -m app.evaluation.capture

loads the pages on which something new has to be looked for. ``--refresh`` loads all pages
again, which is only useful together with a new profile. A page that cannot be loaded stays
as it was. Websites change, so gold facts can lose their proof; they have to be verified again.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
import unicodedata
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from bs4.element import NavigableString
from pydantic import HttpUrl, ValidationError

from app.browser import (
    BOT_NAME,
    USER_AGENT,
    BrowserClient,
    BrowserLaunchError,
    PageLoadError,
    RenderedPage,
)
from app.config import PROJECT_ROOT, Settings
from app.evaluation.dataset import (
    EVALUATION_DIR,
    BenchmarkError,
    FactCategory,
    GoldDataset,
    GoldFact,
    load_dataset,
)
from app.evaluation.normalize import is_on_site, profile_key, url_key
from app.evaluation.predictions import load_profiles, profile_facts
from app.evaluation.sources import (
    CapturedLink,
    CapturedPage,
    CapturedSite,
    Place,
    Quotation,
    Sources,
    contains_address,
    squeeze,
    states,
    unproven_facts,
)
from app.robots import RobotsPolicy
from app.schemas import CompanyProfile
from app.utils import configure_logging

logger = logging.getLogger(__name__)

ROBOTS_TIMEOUT_SECONDS = 10.0
RENDER_WAIT_MS = 10_000  # Longer than in the crawl: a missing line would look like a mistake.

_INVISIBLE_TAGS = ("script", "style", "noscript", "template", "svg", "head")
_LINE_TAGS = tuple(
    "address article aside blockquote br button dd details dialog div dl dt fieldset figcaption"
    " figure footer form h1 h2 h3 h4 h5 h6 header hr label legend li main menu nav ol option p"
    " pre section summary table tbody td tfoot th thead tr ul".split()
)
_USEFUL_LINK = re.compile(r"mailto:.+@.+|https?://([\w-]+\.)*linkedin\.com/in/.+", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class PageText:
    """Everything that a page says. It is searched, and then forgotten."""

    title: str
    descriptions: list[str]
    lines: list[str]
    links: list[CapturedLink]


@dataclass(slots=True)
class Wanted:
    """What to look for on a page."""

    url: str
    quotes: list[str] = field(default_factory=list)
    facts: list[GoldFact] = field(default_factory=list)  # From pages that were not visited.
    targets: set[str] = field(default_factory=set)  # Addresses and profiles behind links.

    @property
    def key(self) -> str:
        """Return a short key that changes if anything else has to be looked for."""
        facts = sorted([fact.category, fact.person or "", *fact.accepted] for fact in self.facts)
        text = json.dumps([sorted(set(self.quotes)), facts, sorted(self.targets)])
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def wanted_pages(
    profiles: Mapping[str, CompanyProfile], dataset: GoldDataset
) -> dict[str, Wanted]:
    """Return what has to be looked up, by the key of the page."""
    wanted: dict[str, Wanted] = {}

    def on_page(url: str) -> Wanted:
        return wanted.setdefault(url_key(url), Wanted(url))

    for gold in dataset.facts:
        if gold.is_verified:
            page, quote = on_page(str(gold.source_url)), gold.quote or ""
            page.quotes.append(quote)
            if not states(quote, (), gold):  # Only a link can have it.
                page.targets.add(gold.value or "")
    for company in dataset.companies:
        profile = profiles.get(company.domain)
        if profile is None:
            continue
        visited = {url_key(str(url)) for url in profile.crawl_metadata.successful_pages}
        elsewhere = [
            gold
            for gold in dataset.facts_of(company.domain)
            if gold.is_verified and url_key(str(gold.source_url)) not in visited
        ]
        linked = (FactCategory.EMAIL, FactCategory.LINKEDIN)
        targets = {gold.value or "" for gold in elsewhere if gold.category in linked}
        targets |= {str(leader.linkedin_url or "") for leader in profile.leadership.data}
        for citation in (item for _, fact in profile_facts(profile) for item in fact.evidence):
            if is_on_site(str(citation.source_url), company.domain):
                page = on_page(str(citation.source_url))
                page.quotes.append(citation.quote)
                page.facts = elsewhere
                page.targets |= targets - {""}
    return wanted


def read_page(page: RenderedPage) -> PageText:
    """Turn a page into lines of text. Nothing visible is left out or judged."""
    soup = BeautifulSoup(page.html, "html.parser")
    descriptions = [
        _clean(str(tag["content"]))
        for tag in soup.select("meta[name=description], meta[property='og:description']")
        if tag.get("content")
    ]
    links = [
        CapturedLink(
            text=_clean(tag.get_text(" ") or str(tag.get("aria-label") or "")),
            url=str(tag["href"]).strip().split("?")[0],  # Without a prepared message.
        )
        for tag in soup.select("a[href]")
        if _USEFUL_LINK.fullmatch(str(tag["href"]).strip())
    ]
    for tag in soup(_INVISIBLE_TAGS):
        tag.decompose()
    for text in soup.find_all(string=True):
        if type(text) is NavigableString:  # Not a comment.
            text.replace_with(re.sub(r"\s+", " ", text))
    for tag in soup(_LINE_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return PageText(
        title=_clean(page.title),
        descriptions=list(dict.fromkeys(filter(None, descriptions))),
        lines=[line for text in soup.get_text().split("\n") if (line := _clean(text))],
        links=list({(link.text, link.url): link for link in links}.values()),
    )


def look_up(page: PageText, wanted: Wanted, captured_on: date) -> CapturedPage:
    """Search a page, and return only what was looked for."""
    results = {quote: _find(quote, page) for quote in wanted.quotes}
    found = {squeeze(result.text): result for result in results.values() if result}
    sentences = [part for line in page.lines for part in _SENTENCE_END.split(line)]
    mentions = [
        min((text for text in sentences if states(text, (), fact)), key=len, default="")
        for fact in wanted.facts
    ]
    return CapturedPage(
        url=HttpUrl(wanted.url),
        captured_on=captured_on,
        looked_for=wanted.key,
        quotations=[
            result
            for key, result in found.items()
            if not any(key in other for other in found if other != key)  # Part of another one.
        ],
        not_found=[quote for quote, result in results.items() if result is None],
        mentions=list(dict.fromkeys(filter(None, mentions))),
        links=[
            link
            for link in page.links
            if any(_leads_to(link.url, target) for target in wanted.targets)
        ],
    )


def _leads_to(url: str, target: str) -> bool:
    if "@" in target:
        return contains_address(url, target)
    return profile_key(url) == profile_key(target)


def _find(quote: str, page: PageText) -> Quotation | None:
    """Return a quotation in the spelling of the page, with its line breaks."""
    wanted = squeeze(quote)
    places = [
        (Place.TEXT, "\n".join(page.lines)),
        (Place.TITLE, page.title),
        *((Place.DESCRIPTION, text) for text in page.descriptions),
    ]
    for place, text in places:
        start = squeeze(text).find(wanted)
        if wanted and start >= 0:
            visible = [index for index, char in enumerate(text) if squeeze(char)]
            end = visible[start + len(wanted) - 1] + 1
            return Quotation(text=text[visible[start] : end], place=place)
    return None


async def capture(
    pages: Collection[Wanted], settings: Settings
) -> tuple[list[CapturedPage], list[str]]:
    """Load pages politely: one at a time from each site, and only where robots.txt allows it.

    Returns what was found, and what went wrong with the other pages.
    """
    sites: dict[str, list[Wanted]] = {}
    for page in pages:
        sites.setdefault(url_key(page.url).split("/")[0], []).append(page)
    captured: list[CapturedPage] = []
    problems: list[str] = []

    async def capture_site(browser: BrowserClient, robots: RobotsPolicy, site: str) -> None:
        for wanted in sites[site]:
            url = wanted.url
            if not await robots.is_allowed(url):
                problems.append(f"{url}: robots.txt does not allow it")
                continue
            try:
                rendered = await browser.load(url)
            except PageLoadError as exc:
                problems.append(f"{url}: {exc}")
                continue
            finally:
                await asyncio.sleep(
                    max(settings.crawl_delay_ms / 1000, await robots.crawl_delay(url))
                )
            if rendered.status_code != 200:
                problems.append(f"{url}: HTTP {rendered.status_code}")
                continue
            captured.append(look_up(read_page(rendered), wanted, date.today()))

    async with (
        httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            timeout=ROBOTS_TIMEOUT_SECONDS,
            follow_redirects=True,
        ) as http,
        BrowserClient(settings) as browser,
    ):
        robots = RobotsPolicy(http, BOT_NAME, settings.max_page_attempts)
        await asyncio.gather(*(capture_site(browser, robots, site) for site in sites))
    return captured, problems


def main(argv: Sequence[str] = ()) -> int:
    """Run the command line. 0 means success, 1 missing pages or facts, 2 invalid input."""
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.capture",
        description="Look up the quotations of the profiles and gold facts on the websites.",
    )
    parser.add_argument("--predictions", type=Path, default=PROJECT_ROOT / "output/output.json")
    parser.add_argument("--gold", type=Path, default=EVALUATION_DIR / "gold_dataset.json")
    parser.add_argument("--sources", type=Path, default=EVALUATION_DIR / "sources")
    parser.add_argument("--refresh", action="store_true", help="load all pages again")
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.gold)
        profiles = load_profiles(args.predictions)
        pages = _load_sites(args.sources)
        settings = Settings(render_wait_ms=RENDER_WAIT_MS)
    except (BenchmarkError, ValidationError) as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)

    wanted = wanted_pages(profiles, dataset)
    pages = {key: page for key, page in pages.items() if key in wanted}
    known = {} if args.refresh else {key: page.looked_for for key, page in pages.items()}
    new = [page for key, page in wanted.items() if known.get(key) != page.key]
    try:
        captured, problems = asyncio.run(capture(new, settings)) if new else ([], [])
    except BrowserLaunchError as exc:
        print(f"The browser could not be started: {exc}", file=sys.stderr)
        return 1
    pages |= {url_key(str(page.url)): page for page in captured}
    _save_sites(args.sources, pages.values(), dataset)

    problems += unproven_facts(dataset, Sources(pages.values()))
    print(f"{len(captured)} pages captured, {len(pages)} of {len(wanted)} available")
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    return 1 if problems else 0


def _load_sites(folder: Path) -> dict[str, CapturedPage]:
    """Return the pages of earlier runs by their key."""
    pages = Sources.load(folder).pages() if any(folder.glob("*.json")) else []
    return {url_key(str(page.url)): page for page in pages}


def _save_sites(folder: Path, pages: Iterable[CapturedPage], dataset: GoldDataset) -> None:
    """Write one file for each company, with the pages in a fixed order."""
    folder.mkdir(parents=True, exist_ok=True)
    ordered = sorted(pages, key=lambda page: str(page.url))
    for company in dataset.companies:
        own = [page for page in ordered if is_on_site(str(page.url), company.domain)]
        site = CapturedSite(company_domain=company.domain, pages=own)
        text = json.dumps(site.model_dump(mode="json"), indent=1, ensure_ascii=False)
        (folder / f"{company.domain}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def _clean(text: str) -> str:
    """Collapse white space, and drop characters that cannot be seen."""
    visible = (char for char in text if unicodedata.category(char) != "Cf")
    return " ".join("".join(visible).split())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
