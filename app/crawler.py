"""Crawling: an agent that collects the pages a company's profile can be made from.

A crawl loads the homepage and then repeats three things: measure what is still missing,
let the planner choose the next pages or a Google search, and do that. It ends when
nothing is missing, nothing promising is left, or a budget is used up.
Problems with individual pages are recorded in the result, never raised.
"""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic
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
from app.content_extractor import prepare_page
from app.gaps import Findings
from app.leads import possible_leaders
from app.navigation import Frontier, NavigationState, Planner, Search, Stop, Visit
from app.robots import RobotsPolicy
from app.schemas import (
    AgentTool,
    CompanyDocument,
    ContentStats,
    CrawlMetadata,
    CrawlResult,
    InformationNeed,
    NavigationAction,
    PageOutcome,
    PageResult,
    ProcessingStatus,
    Rendering,
    SearchResult,
    StopReason,
)
from app.search import SearchError, SearchProvider, normalize_results, open_search
from app.urls import (
    brand_pattern,
    homepage_url,
    is_in_scope,
    normalize_url,
    page_key,
    site_domain,
)
from app.utils import log_fields, retry_while

logger = logging.getLogger(__name__)

Sleep = Callable[[float], Awaitable[None]]
T = TypeVar("T")

HOMEPAGE_RELEVANCE = 100

ROBOTS_TIMEOUT_SECONDS = 10.0
MAX_ROBOTS_DELAY_SECONDS = 30.0  # Hosts asking for more only get their homepage loaded.

# After "too many requests", the whole site is left alone for as long as it asks for. That is
# done for a few pages only, and not at all if it asks for more than the crawler can wait.
DEFAULT_PAUSE_SECONDS = 5.0
MAX_PAUSE_SECONDS = 30.0
MAX_PAUSES = 2
TOO_MANY_REQUESTS = 429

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
        waited = ", even after a longer wait" if page.rendering is Rendering.MISSING else ""
        return (
            PageOutcome.NO_CONTENT,
            f"The page has almost no text ({len(text)} characters{waited})",
        )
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


def _seconds_to_wait(retry_after: str | None) -> float:
    """Read a Retry-After header, which is a number of seconds or a date."""
    if not retry_after:
        return DEFAULT_PAUSE_SECONDS
    if retry_after.strip().isdecimal():
        return float(retry_after)
    try:
        until = parsedate_to_datetime(retry_after)
        return max((until - datetime.now(UTC)).total_seconds(), 0.0)
    except (ValueError, TypeError):  # Not a date, or one without a time zone.
        return DEFAULT_PAUSE_SECONDS


# --- Crawling ----------------------------------------------------------------


class PageLoader(Protocol):
    """What the crawler needs from a browser."""

    async def load(self, url: str) -> RenderedPage: ...


@dataclass(frozen=True, slots=True)
class _Visit:
    result: PageResult
    links: tuple[Link, ...] = ()
    retry_after: str | None = None


class DomainCrawler:
    """Crawls one company's site. Create a new instance for each crawl.

    This is the agent: it has five tools, a state and a planner (``app.navigation``). The
    planner chooses between ``visit_page`` and ``search_google``. After every visit come
    ``discover_links`` and ``inspect_page``, and after every step ``evaluate_gaps``, which
    tells the planner what is still missing.
    """

    def __init__(
        self,
        homepage: str,
        browser: PageLoader,
        http: httpx.AsyncClient,
        settings: Settings,
        sleep: Sleep = asyncio.sleep,
        search: SearchProvider | None = None,
    ) -> None:
        self._homepage = homepage
        self._domain = site_domain(homepage)
        self._browser = browser
        self._settings = settings
        self._sleep = sleep
        self._robots = RobotsPolicy(http, BOT_NAME, settings.max_page_attempts, sleep)
        self._search = search
        self._planner = Planner(settings)
        self._state = NavigationState(
            domain=self._domain,
            frontier=Frontier(self._domain),
            findings=Findings(self._domain),
            can_search=search is not None,
        )
        self._turn = asyncio.Lock()
        self._last_load = float("-inf")
        self._paused_until = float("-inf")
        self._pauses = 0

    async def run(self) -> CrawlResult:
        """Crawl the site and return every page tried, homepage first."""
        logger.info(log_fields("crawl_started", domain=self._domain))
        self._state.frontier.mark_done(self._homepage)
        if refusal := await self._homepage_refusal():
            self._record(refusal)
            stopped = StopReason.HOMEPAGE_UNAVAILABLE
        else:
            stopped = await self._navigate()

        navigation = self._state.log(stopped)
        result = CrawlResult(
            website_url=self._homepage,
            pages=list(self._state.pages.values()),
            navigation=navigation,
        )
        metadata = result.metadata()
        logger.info(
            log_fields(
                "crawl_finished",
                domain=self._domain,
                status=metadata.processing_status,
                visited=len(metadata.pages_visited),
                successful=len(metadata.successful_pages),
                searches=navigation.searches,
                stopped=stopped,
                missing=",".join(navigation.missing) or None,
            )
        )
        return result

    # --- Navigation ----------------------------------------------------------

    async def _navigate(self) -> StopReason:
        """Take one step after another, until the planner says stop."""
        started = monotonic()
        await self._visit_step([self._homepage], "every crawl starts at the homepage")
        if not any(p.outcome is PageOutcome.SUCCESS for p in self._state.pages.values()):
            return StopReason.HOMEPAGE_UNAVAILABLE
        try:
            while True:
                match self._planner.next_step(self._state, monotonic() - started):
                    case Stop(reason):
                        return reason
                    case Search(query, reason):
                        await self._search_step(query, reason)
                    case Visit(reason=reason, found=found, audience=audience) as visit:
                        # Empty if robots.txt forbids all that was waiting.
                        if urls := await self._next_batch(visit):
                            self._state.found_pages_requested += len(urls) if found else 0
                            self._state.audience_pages_requested += len(urls) if audience else 0
                            await self._visit_step(urls, reason)
        except Exception as exc:  # The pages loaded so far are still useful.
            _log_crash("navigation_crashed", self._homepage, exc)
            return StopReason.ERROR

    async def _visit_step(self, urls: Sequence[str], reason: str) -> None:
        state = self._state
        state.steps += 1
        state.pages_requested += len(urls)
        done = []
        visits = await asyncio.gather(*map(self.visit_page, urls))
        for url, visit in zip(urls, visits, strict=True):
            new_links, found = 0, []
            # What a page for one group of customers says is left to the LLM.
            if self._record(visit.result) and not visit.result.for_audience:
                new_links = self.discover_links(url, visit)
                found = await self.inspect_page(visit.result)
            done.append((url, visit.result.outcome.value, new_links, found))
        missing = self.evaluate_gaps()
        state.actions += [
            NavigationAction(
                step=state.steps,
                tool=AgentTool.VISIT_PAGE,
                target=url,
                reason=reason,
                outcome=outcome,
                new_links=new_links,
                found=found,
                missing=missing,
            )
            for url, outcome, new_links, found in done
        ]

    async def _search_step(self, query: str, reason: str) -> None:
        state = self._state
        state.steps += 1
        state.queries.add(query)
        results, outcome = await self.search_google(query)
        state.search_results += results
        new_links = state.frontier.add_results(results)
        names = possible_leaders(results, brand_pattern(self._domain))
        state.actions.append(
            NavigationAction(
                step=state.steps,
                tool=AgentTool.SEARCH_GOOGLE,
                target=query,
                reason=reason,
                outcome=outcome,
                new_links=new_links,
                found=[f"possible leader: {name}" for name in names],
                missing=self.evaluate_gaps(),
            )
        )

    # --- Tools ---------------------------------------------------------------

    def discover_links(self, requested: str, visit: _Visit) -> int:
        """Queue the promising links of a page, and return how many are new."""
        frontier = self._state.frontier
        next_pages = frontier.add_next_page(visit.links, requested, str(visit.result.url))
        return next_pages + frontier.add(visit.links)

    async def inspect_page(self, result: PageResult) -> list[str]:
        """Look for what a profile needs, and return what is new. Never raises."""
        if result.outcome is not PageOutcome.SUCCESS:
            return []

        def inspect() -> list[str]:
            return self._state.findings.add(prepare_page(result, self._settings))

        try:
            return await asyncio.to_thread(inspect)
        except Exception as exc:  # The page can still be useful to the LLM.
            _log_crash("inspection_crashed", str(result.url), exc)
            return []

    async def search_google(self, query: str) -> tuple[list[SearchResult], str]:
        """Search, and return the results with a description of the outcome. Never raises.

        After a failure, this company's crawl goes on without searching. The service has
        already been tried several times by then.
        """
        try:
            if self._search is None:
                raise SearchError("Searching is turned off")
            results = normalize_results(await self._search.search(query), query, self._domain)
        except SearchError as exc:
            problem = str(exc)
        except Exception as exc:  # No trace: the request that failed contains the API key.
            problem = f"Unexpected problem: {type(exc).__name__}"
        else:
            logger.info(log_fields("searched", domain=self._domain, results=len(results)))
            return results, f"{len(results)} results"
        self._state.can_search = False
        logger.warning(log_fields("search_failed", domain=self._domain, error=problem))
        return [], problem

    def evaluate_gaps(self) -> list[InformationNeed]:
        """Update and return what is still missing."""
        self._state.missing = self._state.findings.missing(self._state.search_results)
        return self._state.missing

    # --- Pages ---------------------------------------------------------------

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

    async def _next_batch(self, visit: Visit) -> list[str]:
        batch: list[str] = []
        state, frontier = self._state, self._state.frontier

        def pop() -> str | None:
            if visit.audience:
                return frontier.pop_audience_page()
            if visit.found:
                return frontier.pop_found(state.findings.leaders)
            return frontier.pop(state.missing, visit.indexes)

        while len(batch) < visit.size and (url := pop()):
            if not await self._robots.is_allowed(url):
                logger.info(log_fields("page_skipped", url=url, reason="robots.txt"))
            elif await self._robots.crawl_delay(url) > MAX_ROBOTS_DELAY_SECONDS:
                logger.info(log_fields("page_skipped", url=url, reason="crawl delay too long"))
            else:
                batch.append(url)
        return batch

    def _record(self, result: PageResult) -> bool:
        """Store a result, and tell whether it is a page that was not known yet."""
        pages, url = self._state.pages, str(result.url)
        key = page_key(url)
        known = pages.get(key)
        succeeded = result.outcome is PageOutcome.SUCCESS
        # The failure of another page must stay visible, even if an optional one leads there.
        is_optional = result.for_audience and not (known and known.for_audience)
        if known and (known.outcome is PageOutcome.SUCCESS or not succeeded or is_optional):
            logger.info(log_fields("page_dropped", url=url, reason="redirect to a known page"))
            return False
        pages[key] = result
        self._state.frontier.mark_done(url)
        return True

    async def visit_page(self, url: str) -> _Visit:
        """Load a page, retrying transient failures. Never raises for page problems."""
        attempts = 0

        async def attempt() -> _Visit:
            nonlocal attempts
            attempts += 1
            await self._wait_for_turn(url)
            return await self._load(url, attempts)

        retrying = retry_while(_is_transient, self._settings.max_page_attempts, self._sleep)
        visit: _Visit = await retrying(attempt)
        if attempts < self._settings.max_page_attempts and self._pause_after(visit):
            visit = await attempt()
        logger.info(
            log_fields(
                "page_visited",
                url=visit.result.url,
                outcome=visit.result.outcome,
                status=visit.result.status_code,
                attempts=attempts,
                rendering=visit.result.rendering,
                error=None if visit.result.outcome in _QUOTING_OUTCOMES else visit.result.error,
            )
        )
        return visit

    def _pause_after(self, visit: _Visit) -> bool:
        """Pause the crawl of this site if it asks for that, and tell whether to try again."""
        if visit.result.status_code != TOO_MANY_REQUESTS or self._pauses >= MAX_PAUSES:
            return False
        seconds = _seconds_to_wait(visit.retry_after)
        if seconds > MAX_PAUSE_SECONDS:
            return False
        self._pauses += 1
        self._paused_until = asyncio.get_running_loop().time() + seconds
        logger.info(log_fields("site_paused", domain=self._domain, seconds=round(seconds)))
        return True

    async def _load(self, url: str, attempts: int) -> _Visit:
        try:
            page = await self._browser.load(url)
            outcome, error = judge_page(page, self._domain)
            target = normalize_url(page.url) or url
            if (
                outcome is PageOutcome.SUCCESS
                and target != url
                and not await self._robots.is_allowed(target)
            ):
                outcome, error = PageOutcome.DISALLOWED, "Redirected to where robots.txt forbids"
        except PageTimeoutError as exc:
            page, outcome, error = None, PageOutcome.TIMEOUT, str(exc)
        except PageLoadError as exc:
            page, outcome, error = None, PageOutcome.NETWORK_ERROR, str(exc)
        except Exception as exc:  # One page must never end the whole crawl.
            _log_crash("page_crashed", url, exc)
            page, outcome, error = None, PageOutcome.ERROR, f"{type(exc).__name__}: {exc}"

        status_code = page.status_code if page else None
        relevance = (
            HOMEPAGE_RELEVANCE if url == self._homepage else self._state.frontier.score_of(url)
        )
        found_by_search = self._state.frontier.is_from_search(url)
        for_audience = self._state.frontier.is_for_audience(url)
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
                    found_by_search=found_by_search,
                    for_audience=for_audience,
                    rendering=page.rendering if page else None,
                ),
                retry_after=page.retry_after if page else None,
            )
        result = PageResult(
            url=normalize_url(page.url) or url,
            outcome=outcome,
            status_code=status_code,
            attempts=attempts,
            relevance=relevance,
            title=page.title,
            html=page.html,
            found_by_search=found_by_search,
            for_audience=for_audience,
            rendering=page.rendering,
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
            remaining = max(self._last_load + delay, self._paused_until) - clock()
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
        open_search(settings) as search,
    ):

        async def crawl(homepage: str) -> T:
            async with limit:
                try:
                    crawler = DomainCrawler(
                        homepage, browser, http, settings, asyncio.sleep, search
                    )
                    result = await crawler.run()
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
            optional_pages=crawled.optional_pages,
        ),
        pages=[],
        emails=[],
        linkedin_profiles=[],
        stats=ContentStats(html_chars=0, cleaned_chars=0, text_chars=0, estimated_tokens=0),
        navigation=crawl.navigation,
    )


def _log_crash(event: str, url: str, exc: Exception) -> None:
    """Log an unexpected error by its type, because its message may quote page content."""
    logger.error(
        log_fields(event, url=url, error=type(exc).__name__),
        exc_info=exc if logger.isEnabledFor(logging.DEBUG) else None,
    )
