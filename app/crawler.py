"""Crawling: deciding which pages of a company's site to visit, and visiting them.

A crawl loads the homepage, ranks the links it finds, then repeatedly visits the
most relevant ones until the page limit is reached or nothing useful is left.
Problems with individual pages are recorded in the result, never raised.
"""

import asyncio
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import httpx

from app.browser import (
    BOT_NAME,
    USER_AGENT,
    BrowserClient,
    Link,
    PageLoadError,
    PageTimeoutError,
    RenderedPage,
)
from app.config import Settings
from app.robots import RobotsPolicy
from app.schemas import (
    CompanyDocument,
    ContentStats,
    CrawlMetadata,
    CrawlResult,
    PageOutcome,
    PageResult,
    ProcessingStatus,
)
from app.urls import (
    Relevance,
    homepage_url,
    is_in_scope,
    normalize_url,
    page_key,
    score_link,
    site_domain,
)
from app.utils import log_fields, retry_while

logger = logging.getLogger(__name__)

Sleep = Callable[[float], Awaitable[None]]
T = TypeVar("T")

HOMEPAGE_RELEVANCE = 100

ROBOTS_TIMEOUT_SECONDS = 10.0
MAX_ROBOTS_DELAY_SECONDS = 30.0  # Hosts asking for more only get their homepage loaded.
REPEAT_CATEGORY_PENALTY = 15  # Per page already chosen from the category, for variety.

# --- Judging a loaded page ---------------------------------------------------

MIN_TEXT_LENGTH = 50
MAX_CHALLENGE_LENGTH = 1_500  # Challenge pages are short; real pages may mention these words.

_BLOCKED_STATUS_CODES = frozenset({403, 429})
_TRANSIENT_STATUS_CODES = frozenset({408, 500, 502, 503, 504})
# Their error texts may quote the page, so they are not logged.
_QUOTING_OUTCOMES = frozenset({PageOutcome.NO_CONTENT, PageOutcome.ERROR})
_PERMANENT_NETWORK_ERRORS = ("ERR_NAME_NOT_RESOLVED", "ERR_CERT", "Download is starting")

_CHALLENGE_TITLE = re.compile(
    r"just a moment|attention required|access denied|are you (a )?(human|robot)"
    r"|pardon our interruption|security check|bot verification|request blocked",
    re.IGNORECASE,
)
_CHALLENGE_TEXT = re.compile(
    r"checking your browser|verif(y|ying) (that )?you are (a )?human|unusual traffic"
    r"|enable javascript and cookies to continue|complete the (captcha|security check)"
    r"|incapsula incident|you have been blocked",
    re.IGNORECASE,
)
_NOT_FOUND_TITLE = re.compile(
    r"\bnot found\b|\berror 404\b|\b404 (error|page)\b|^\W*404\W*$", re.IGNORECASE
)


def judge_page(page: RenderedPage, domain: str) -> tuple[PageOutcome, str | None]:
    """Decide whether a loaded page is usable, and if not, why."""
    status = page.status_code
    text = page.text.strip()
    if not is_in_scope(page.url, domain):
        return PageOutcome.OFF_SITE, f"Redirected to {page.url[:400]}"
    is_challenge = len(text) <= MAX_CHALLENGE_LENGTH and (
        _CHALLENGE_TITLE.search(page.title) or _CHALLENGE_TEXT.search(text)
    )
    if status in _BLOCKED_STATUS_CODES or is_challenge:
        return PageOutcome.BLOCKED, f"The site refused automated access (HTTP {status})"
    if status is not None and status >= 400:
        return PageOutcome.HTTP_ERROR, f"HTTP {status}"
    if _NOT_FOUND_TITLE.search(page.title):
        return PageOutcome.NO_CONTENT, f"The page says it does not exist: {page.title[:200]}"
    if len(text) < MIN_TEXT_LENGTH:
        return PageOutcome.NO_CONTENT, f"The page has almost no text ({len(text)} characters)"
    return PageOutcome.SUCCESS, None


def _is_transient(visit: "_Visit") -> bool:
    """Tell whether trying again could help."""
    result = visit.result
    match result.outcome:
        case PageOutcome.TIMEOUT:
            return True
        case PageOutcome.HTTP_ERROR:
            return result.status_code in _TRANSIENT_STATUS_CODES
        case PageOutcome.NETWORK_ERROR:
            return not any(code in (result.error or "") for code in _PERMANENT_NETWORK_ERRORS)
        case _:
            return False


# --- Choosing pages ----------------------------------------------------------


class Frontier:
    """Links waiting to be visited. Each page is handed out at most once."""

    def __init__(self, domain: str) -> None:
        self._domain = domain
        self._waiting: dict[str, tuple[str, Relevance]] = {}
        self._done: set[str] = set()
        self._chosen: Counter[str] = Counter()
        self._scores: dict[str, int] = {}

    def add(self, links: Iterable[Link]) -> None:
        """Queue the relevant in-scope links that are new."""
        for link in links:
            url = normalize_url(link.url)
            if url is None or not is_in_scope(url, self._domain):
                continue
            key = page_key(url)
            relevance = score_link(url, link.text, self._domain)
            if key in self._done or relevance is None:
                continue
            known = self._waiting.get(key)
            if known is None or relevance.score > known[1].score:
                self._waiting[key] = (url, relevance)

    def mark_done(self, url: str) -> None:
        """Never hand out this page (again)."""
        key = page_key(url)
        self._done.add(key)
        self._waiting.pop(key, None)

    def pop(self) -> str | None:
        """Return the best remaining URL, or ``None`` if nothing useful is left."""

        def rank(item: tuple[str, Relevance]) -> tuple[int, int, str]:
            url, relevance = item
            penalty = REPEAT_CATEGORY_PENALTY * self._chosen[relevance.category]
            return penalty - relevance.score, len(url), url  # Lowest is best.

        best = min(self._waiting.values(), key=rank, default=None)
        if best is None or rank(best)[0] >= 0:
            return None
        url, relevance = best
        self.mark_done(url)
        self._chosen[relevance.category] += 1
        self._scores[url] = relevance.score
        return url

    def score_of(self, url: str) -> int:
        """Return the relevance score of a URL that was handed out, or 0."""
        return self._scores.get(url, 0)


# --- Crawling ----------------------------------------------------------------


class PageLoader(Protocol):
    """What the crawler needs from a browser."""

    async def load(self, url: str) -> RenderedPage: ...


@dataclass(frozen=True, slots=True)
class _Visit:
    result: PageResult
    links: tuple[Link, ...] = ()


class DomainCrawler:
    """Crawls one company's site. Create a new instance for each crawl."""

    def __init__(
        self,
        homepage: str,
        browser: PageLoader,
        http: httpx.AsyncClient,
        settings: Settings,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._homepage = homepage
        self._domain = site_domain(homepage)
        self._browser = browser
        self._settings = settings
        self._sleep = sleep
        self._robots = RobotsPolicy(http, BOT_NAME, settings.max_page_attempts, sleep)
        self._frontier = Frontier(self._domain)
        self._pages: dict[str, PageResult] = {}
        self._turn = asyncio.Lock()
        self._last_load = float("-inf")

    async def run(self) -> CrawlResult:
        """Crawl the site and return every page tried, homepage first."""
        logger.info(log_fields("crawl_started", domain=self._domain))
        self._frontier.mark_done(self._homepage)
        if refusal := await self._homepage_refusal():
            self._record(_Visit(refusal))
        else:
            self._record(await self._visit(self._homepage))
            await self._visit_best_links()

        result = CrawlResult(website_url=self._homepage, pages=list(self._pages.values()))
        metadata = result.metadata()
        logger.info(
            log_fields(
                "crawl_finished",
                domain=self._domain,
                status=metadata.processing_status,
                visited=len(metadata.pages_visited),
                successful=len(metadata.successful_pages),
            )
        )
        return result

    async def _homepage_refusal(self) -> PageResult | None:
        """Return a result explaining why the site may not be crawled, if so."""
        rules = await self._robots.rules_for(self._homepage)
        if rules.error:
            outcome, error = PageOutcome.NETWORK_ERROR, rules.error
        elif not await self._robots.is_allowed(self._homepage):
            outcome, error = PageOutcome.DISALLOWED, "robots.txt disallows the homepage"
        else:
            return None
        return PageResult(url=self._homepage, outcome=outcome, error=error, attempts=0)

    async def _visit_best_links(self) -> None:
        budget = self._settings.max_pages_per_domain - 1
        while budget > 0:
            batch = await self._next_batch(min(budget, self._settings.max_concurrent_pages))
            if not batch:
                break
            budget -= len(batch)
            for visit in await asyncio.gather(*map(self._visit, batch)):
                self._record(visit)

    async def _next_batch(self, size: int) -> list[str]:
        batch: list[str] = []
        while len(batch) < size and (url := self._frontier.pop()):
            if not await self._robots.is_allowed(url):
                logger.info(log_fields("page_skipped", url=url, reason="robots.txt"))
            elif await self._robots.crawl_delay(url) > MAX_ROBOTS_DELAY_SECONDS:
                logger.info(log_fields("page_skipped", url=url, reason="crawl delay too long"))
            else:
                batch.append(url)
        return batch

    def _record(self, visit: _Visit) -> None:
        """Store a result and queue its links, unless the page is already known."""
        url = str(visit.result.url)
        key = page_key(url)
        known = self._pages.get(key)
        succeeded = visit.result.outcome is PageOutcome.SUCCESS
        if known and (known.outcome is PageOutcome.SUCCESS or not succeeded):
            logger.info(log_fields("page_dropped", url=url, reason="redirect to a known page"))
            return
        self._pages[key] = visit.result
        self._frontier.mark_done(url)
        self._frontier.add(visit.links)

    async def _visit(self, url: str) -> _Visit:
        """Load a page, retrying transient failures. Never raises for page problems."""
        attempts = 0

        async def attempt() -> _Visit:
            nonlocal attempts
            attempts += 1
            await self._wait_for_turn(url)
            return await self._load(url, attempts)

        retrying = retry_while(_is_transient, self._settings.max_page_attempts, self._sleep)
        visit: _Visit = await retrying(attempt)
        logger.info(
            log_fields(
                "page_visited",
                url=visit.result.url,
                outcome=visit.result.outcome,
                status=visit.result.status_code,
                attempts=attempts,
                error=None if visit.result.outcome in _QUOTING_OUTCOMES else visit.result.error,
            )
        )
        return visit

    async def _load(self, url: str, attempts: int) -> _Visit:
        try:
            page = await self._browser.load(url)
            outcome, error = judge_page(page, self._domain)
        except PageTimeoutError as exc:
            page, outcome, error = None, PageOutcome.TIMEOUT, str(exc)
        except PageLoadError as exc:
            page, outcome, error = None, PageOutcome.NETWORK_ERROR, str(exc)
        except Exception as exc:  # One page must never end the whole crawl.
            _log_crash("page_crashed", url, exc)
            page, outcome, error = None, PageOutcome.ERROR, f"{type(exc).__name__}: {exc}"

        status_code = page.status_code if page else None
        relevance = (
            HOMEPAGE_RELEVANCE if url == self._homepage else self._frontier.score_of(url)
        )
        if page is None or outcome is not PageOutcome.SUCCESS:
            error = (error or "Unknown problem")[:500]
            return _Visit(
                PageResult(
                    url=url,
                    outcome=outcome,
                    status_code=status_code,
                    error=error,
                    attempts=attempts,
                    relevance=relevance,
                )
            )
        result = PageResult(
            url=normalize_url(page.url) or url,
            outcome=outcome,
            status_code=status_code,
            attempts=attempts,
            relevance=relevance,
            title=page.title,
            html=page.html,
        )
        return _Visit(result, page.links)

    async def _wait_for_turn(self, url: str) -> None:
        """Space out page loads on this site, even when pages load in parallel."""
        delay = max(
            self._settings.crawl_delay_ms / 1000,
            min(await self._robots.crawl_delay(url), MAX_ROBOTS_DELAY_SECONDS),
        )
        clock = asyncio.get_running_loop().time
        async with self._turn:
            remaining = self._last_load + delay - clock()
            if remaining > 0:
                await self._sleep(remaining)
            self._last_load = clock()


async def crawl_domains(domains: Sequence[str], settings: Settings) -> list[CrawlResult]:
    """Crawl several companies with one shared browser, in the order given.

    Raises the same errors as ``crawl_and_process``.
    """
    return await crawl_and_process(domains, settings, lambda result: result, lambda result: result)


async def crawl_and_process(
    domains: Sequence[str],
    settings: Settings,
    process: Callable[[CrawlResult], T],
    on_failure: Callable[[CrawlResult], T],
) -> list[T]:
    """Crawl several companies, and process each one as soon as its crawl ends.

    Only what ``process`` returns is kept, so page HTML does not pile up in memory.
    It runs in a worker thread, so that it does not hold up the other crawls.

    If ``process`` fails, it is not tried again. ``on_failure`` returns the company's result
    instead, and the other companies carry on. It should do as little as possible, because
    nothing handles its own errors. See ``failed_document``.

    Raises:
        ValueError: If a domain is not a usable web address.
        BrowserLaunchError: If the browser cannot be started.
    """
    homepages = list(dict.fromkeys(homepage_url(domain) for domain in domains))
    limit = asyncio.Semaphore(settings.max_concurrent_domains)
    async with (
        BrowserClient(settings) as browser,
        httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            timeout=ROBOTS_TIMEOUT_SECONDS,
        ) as http,
    ):

        async def crawl(homepage: str) -> T:
            async with limit:
                try:
                    result = await DomainCrawler(homepage, browser, http, settings).run()
                except Exception as exc:  # One company must never end the others' crawls.
                    _log_crash("crawl_crashed", homepage, exc)
                    failure = PageResult(
                        url=homepage,
                        outcome=PageOutcome.ERROR,
                        error=f"{type(exc).__name__}: {exc}"[:500],
                        attempts=0,
                    )
                    result = CrawlResult(website_url=homepage, pages=[failure])
                try:
                    return await asyncio.to_thread(process, result)
                except Exception as exc:  # The same goes for preparing its content.
                    _log_crash("preparation_crashed", homepage, exc)
                    return on_failure(result)

        return await asyncio.gather(*map(crawl, homepages))


def failed_document(crawl: CrawlResult) -> CompanyDocument:
    """Return an empty document for a company whose content could not be prepared.

    It says which pages were visited, and does not look at what is on them.
    """
    crawled = crawl.metadata()
    return CompanyDocument(
        website_url=crawl.website_url,
        crawl_metadata=CrawlMetadata(
            processing_status=ProcessingStatus.FAILED,
            pages_visited=crawled.pages_visited,
            successful_pages=crawled.successful_pages,
        ),
        pages=[],
        emails=[],
        linkedin_profiles=[],
        stats=ContentStats(html_chars=0, cleaned_chars=0, text_chars=0, estimated_tokens=0),
    )


def _log_crash(event: str, url: str, exc: Exception) -> None:
    """Log an unexpected error by its type, because its message may quote page content."""
    logger.error(
        log_fields(event, url=url, error=type(exc).__name__),
        exc_info=exc if logger.isEnabledFor(logging.DEBUG) else None,
    )
