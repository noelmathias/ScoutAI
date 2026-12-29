"""Tests for the crawler, using a simulated browser and robots.txt server."""

import asyncio
import logging
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from app import crawler as crawler_module
from app.browser import Link, PageLoadError, PageTimeoutError, RenderedPage
from app.config import Settings
from app.content_extractor import prepare_company
from app.crawler import (
    DomainCrawler,
    Frontier,
    crawl_and_process,
    crawl_domains,
    failed_document,
    judge_page,
)
from app.schemas import (
    CompanyDocument,
    CrawlResult,
    PageOutcome,
    PageResult,
    ProcessingStatus,
)

HOME = "https://acme.com/"
TEXT = "Acme makes scheduling software that small clinics use every day. " * 3


def page(
    url: str,
    links: Iterable[str] = (),
    status: int | None = 200,
    title: str = "Acme",
    text: str = TEXT,
) -> RenderedPage:
    """Return a rendered page. Links are paths or full URLs."""
    return RenderedPage(
        url=url,
        status_code=status,
        title=title,
        text=text,
        html=f"<html>{text}</html>",
        links=tuple(Link(httpx.URL(HOME).join(link).__str__(), "") for link in links),
    )


class FakeBrowser:
    """Serves prepared pages. A list is served one item per attempt."""

    def __init__(self, site: dict[str, Any]) -> None:
        self.site = {str(httpx.URL(HOME).join(path)): item for path, item in site.items()}
        self.requests: list[str] = []
        self.active = self.most_active = 0

    async def load(self, url: str) -> RenderedPage:
        self.requests.append(url)
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        item = self.site.get(url, page(url, status=404))
        if isinstance(item, list):
            item = item.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Crawl:
    """Runs one crawl and keeps what happened."""

    def __init__(self, site: dict[str, Any], robots: str = "", **settings: Any) -> None:
        self.browser = FakeBrowser(site)
        self.pauses: list[float] = []
        self.result = asyncio.run(self._run(robots, Settings(**settings)))
        self.outcomes = {
            httpx.URL(str(item.url)).path: item.outcome.value for item in self.result.pages
        }

    async def _run(self, robots: str, settings: Settings) -> CrawlResult:
        async def sleep(seconds: float) -> None:
            self.pauses.append(seconds)

        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=robots))
        async with httpx.AsyncClient(transport=transport) as http:
            return await DomainCrawler(HOME, self.browser, http, settings, sleep).run()


def home(*links: str) -> RenderedPage:
    return page(HOME, links)


def ok(*paths: str) -> dict[str, RenderedPage]:
    return {path: page(HOME.rstrip("/") + path) for path in paths}


# --- Choosing pages ----------------------------------------------------------


def test_homepage_is_first_and_the_best_links_follow() -> None:
    crawl = Crawl(
        {
            "/": home("/careers", "/login", "/pricing", "/privacy", "/blog", "/contact", "/about"),
            **ok("/careers", "/pricing", "/contact", "/about"),
        },
        max_concurrent_pages=1,
    )

    assert list(crawl.outcomes) == ["/", "/about", "/contact", "/pricing", "/careers"]
    assert set(crawl.outcomes.values()) == {"success"}


def test_links_found_on_later_pages_are_followed() -> None:
    crawl = Crawl({"/": home("/about"), "/about": page(f"{HOME}about", ["/team"]), **ok("/team")})

    assert list(crawl.outcomes) == ["/", "/about", "/team"]


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_page_limit_is_never_exceeded(limit: int) -> None:
    paths = ["/about", "/team", "/contact", "/pricing", "/product", "/customers"]

    crawl = Crawl({"/": home(*paths), **ok(*paths)}, max_pages_per_domain=limit)

    assert len(crawl.browser.requests) == limit


def test_site_whose_pages_link_forever_ends_at_the_limit() -> None:
    class EndlessBrowser(FakeBrowser):
        async def load(self, url: str) -> RenderedPage:
            self.requests.append(url)
            number = len(self.requests)
            return page(url, [f"/team/{number}/about", f"/about?page={number}", "/", url])

    browser = EndlessBrowser({})

    async def run() -> CrawlResult:
        transport = httpx.MockTransport(lambda _: httpx.Response(404))
        async with httpx.AsyncClient(transport=transport) as http:
            settings = Settings(max_pages_per_domain=10, crawl_delay_ms=0)
            return await DomainCrawler(HOME, browser, http, settings).run()

    asyncio.run(run())

    assert len(browser.requests) == len(set(browser.requests)) <= 10


def test_equivalent_links_are_visited_once() -> None:
    crawl = Crawl(
        {
            "/": home(
                "/",
                "/about",
                "/about/",
                "/about#team",
                "/about?utm_source=footer",
                "http://acme.com/about",
                "https://www.acme.com/about",
                "/de/about",
            ),
            **ok("/about"),
        }
    )

    assert crawl.browser.requests == [HOME, f"{HOME}about"]


def test_other_domains_are_never_visited() -> None:
    crawl = Crawl(
        {
            "/": home(
                "https://notacme.com/about",
                "https://acme.com.evil.com/team",
                "https://www.linkedin.com/company/acme/about",
                "https://eu.acme.com/about",
            ),
            "https://eu.acme.com/about": page("https://eu.acme.com/about"),
        }
    )

    assert crawl.browser.requests == [HOME, "https://eu.acme.com/about"]


def test_one_category_does_not_use_up_the_page_limit() -> None:
    frontier = Frontier("acme.com")
    products = [f"https://acme.com/product/{name}" for name in "abcdefgh"]
    frontier.add(Link(url, "") for url in [*products, "https://acme.com/careers"])

    chosen = [url for url in iter(frontier.pop, None)]

    assert "https://acme.com/careers" in chosen[:2]
    assert len(chosen) < 5


def test_relevance_is_recorded_for_every_page() -> None:
    crawl = Crawl({"/": home("/careers", "/about"), **ok("/about")})

    relevance = {httpx.URL(str(p.url)).path: p.relevance for p in crawl.result.pages}
    assert relevance["/"] == 100
    assert relevance["/about"] > relevance["/careers"] > 0  # Careers failed with a 404.


# --- Politeness --------------------------------------------------------------


def test_pages_disallowed_by_robots_are_skipped() -> None:
    crawl = Crawl(
        {"/": home("/about", "/team"), **ok("/about", "/team")},
        robots="User-agent: *\nDisallow: /team",
    )

    assert crawl.browser.requests == [HOME, f"{HOME}about"]


def test_disallowed_homepage_is_reported_but_not_requested() -> None:
    crawl = Crawl({"/": home("/about")}, robots="User-agent: *\nDisallow: /")

    assert crawl.browser.requests == []
    assert crawl.outcomes == {"/": "disallowed"}
    metadata = crawl.result.metadata()
    assert (metadata.processing_status, metadata.pages_visited) == ("failed", [])


@pytest.mark.parametrize(
    ("robots", "expected"),
    [("", 1.5), ("User-agent: *\nCrawl-delay: 4", 4), ("User-agent: *\nCrawl-delay: 1", 1.5)],
)
def test_page_loads_are_spaced_by_the_longer_delay(robots: str, expected: float) -> None:
    crawl = Crawl(
        {"/": home("/about", "/team"), **ok("/about", "/team")},
        robots=robots,
        crawl_delay_ms=1500,
    )

    assert len(crawl.pauses) == 2  # Before every page except the first.
    assert crawl.pauses == pytest.approx([expected] * 2, abs=0.2)


def test_excessive_crawl_delay_limits_the_crawl_to_the_homepage() -> None:
    crawl = Crawl({"/": home("/about")}, robots="User-agent: *\nCrawl-delay: 600")

    assert crawl.browser.requests == [HOME]


def test_parallel_page_loads_are_limited() -> None:
    paths = ["/about", "/team", "/contact", "/pricing", "/product"]

    crawl = Crawl(
        {"/": home(*paths), **ok(*paths)}, max_concurrent_pages=2, crawl_delay_ms=0
    )

    assert len(crawl.outcomes) == 6
    assert crawl.browser.most_active <= 2


# --- Failures ----------------------------------------------------------------


def test_failed_pages_do_not_affect_the_others() -> None:
    crawl = Crawl(
        {
            "/": home("/about", "/team", "/contact", "/pricing", "/product", "/careers"),
            **ok("/about"),
            "/team": PageTimeoutError("Timeout 30000ms exceeded."),
            "/contact": PageLoadError("net::ERR_CONNECTION_RESET"),
            "/pricing": page(f"{HOME}pricing", status=403),
            "/product": ValueError("a bug"),
            "/careers": page(f"{HOME}careers", status=404),
        }
    )

    assert crawl.outcomes == {
        "/": "success",
        "/about": "success",
        "/team": "timeout",
        "/contact": "network_error",
        "/pricing": "blocked",
        "/product": "error",
        "/careers": "http_error",
    }
    details = {httpx.URL(str(item.url)).path: item for item in crawl.result.pages}
    assert details["/about"].html and details["/about"].error is None
    assert details["/team"].error == "Timeout 30000ms exceeded."
    assert details["/product"].error == "ValueError: a bug"
    assert (details["/careers"].status_code, details["/careers"].error) == (404, "HTTP 404")

    metadata = crawl.result.metadata()
    assert metadata.processing_status is ProcessingStatus.PARTIAL
    assert len(metadata.pages_visited) == 7
    assert [str(url) for url in metadata.successful_pages] == [HOME, f"{HOME}about"]


@pytest.mark.parametrize(
    "failure",
    [
        PageTimeoutError("Timeout"),
        PageLoadError("net::ERR_CONNECTION_RESET"),
        page(HOME, status=503),
    ],
)
def test_transient_failure_is_retried(failure: Any) -> None:
    crawl = Crawl({"/": [failure, home()]}, max_page_attempts=3, crawl_delay_ms=0)

    assert crawl.outcomes == {"/": "success"}
    assert crawl.result.pages[0].attempts == len(crawl.browser.requests) == 2


def test_retries_are_bounded_and_wait_longer_each_time() -> None:
    crawl = Crawl({"/": PageTimeoutError("Timeout")}, max_page_attempts=3, crawl_delay_ms=0)

    assert crawl.outcomes == {"/": "timeout"}
    assert crawl.result.pages[0].attempts == len(crawl.browser.requests) == 3
    assert crawl.pauses == [1, 2]


@pytest.mark.parametrize(
    "failure",
    [
        PageLoadError("net::ERR_NAME_NOT_RESOLVED"),
        page(HOME, status=404),
        page(HOME, status=403),
        page(HOME, status=429),
        page(HOME, text=""),
    ],
)
def test_permanent_failure_is_not_retried(failure: Any) -> None:
    crawl = Crawl({"/": failure}, max_page_attempts=3)

    assert len(crawl.browser.requests) == 1
    assert crawl.result.metadata().processing_status is ProcessingStatus.FAILED


def test_redirect_is_recorded_under_its_final_address() -> None:
    crawl = Crawl(
        {"/": page("https://www.acme.com/?utm_source=x", ["/company"]), "/company": home()}
    )

    # The second page only leads back to the homepage, so it is not listed again.
    assert [str(item.url) for item in crawl.result.pages] == ["https://www.acme.com/"]


def test_homepage_is_not_requested_again_after_redirecting() -> None:
    welcome = replace(page(f"{HOME}welcome"), links=(Link(HOME, "About us"),))

    crawl = Crawl({"/": welcome})

    assert crawl.browser.requests == [HOME]


def test_page_reached_by_redirect_replaces_its_earlier_failure() -> None:
    crawl = Crawl(
        {
            "/": home("/about", "/careers"),
            "/about": PageTimeoutError("Timeout"),
            "/careers": page(f"{HOME}about"),
        },
        max_page_attempts=1,
        max_concurrent_pages=1,
    )

    assert crawl.outcomes == {"/": "success", "/about": "success"}


# --- Judging pages -----------------------------------------------------------


@pytest.mark.parametrize(
    ("loaded", "expected"),
    [
        (page(HOME), PageOutcome.SUCCESS),
        (page(HOME, status=None), PageOutcome.SUCCESS),
        (page("https://other.com/"), PageOutcome.OFF_SITE),
        (page(HOME, status=403), PageOutcome.BLOCKED),
        (page(HOME, status=429), PageOutcome.BLOCKED),
        (page(HOME, status=503, title="Just a moment..."), PageOutcome.BLOCKED),
        (page(HOME, title="Attention Required! | Cloudflare"), PageOutcome.BLOCKED),
        (page(HOME, text="Please verify you are human to continue."), PageOutcome.BLOCKED),
        (page(HOME, text="We detect unusual traffic. " * 200), PageOutcome.SUCCESS),
        (page(HOME, status=401), PageOutcome.HTTP_ERROR),
        (page(HOME, status=404), PageOutcome.HTTP_ERROR),
        (page(HOME, status=500), PageOutcome.HTTP_ERROR),
        (page(HOME, title="Page not found | Acme"), PageOutcome.NO_CONTENT),
        (page(HOME, title="404"), PageOutcome.NO_CONTENT),
        (page(HOME, title="404 Media"), PageOutcome.SUCCESS),
        (page(HOME, text="  Loading...  "), PageOutcome.NO_CONTENT),
    ],
)
def test_judge_page(loaded: RenderedPage, expected: PageOutcome) -> None:
    outcome, error = judge_page(loaded, "acme.com")

    assert outcome is expected
    assert (error is None) == (expected is PageOutcome.SUCCESS)


# --- Several companies -------------------------------------------------------


class SharedBrowser(FakeBrowser):
    async def __aenter__(self) -> "SharedBrowser":
        return self

    async def __aexit__(self, *_: object) -> None:
        pass


def test_companies_are_crawled_once_each_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCrawler:
        def __init__(self, homepage: str, *_: object) -> None:
            self.homepage = homepage

        async def run(self) -> CrawlResult:
            if "broken" in self.homepage:
                raise RuntimeError("a bug")
            return CrawlResult(website_url=self.homepage, pages=[])

    monkeypatch.setattr(crawler_module, "BrowserClient", lambda _: SharedBrowser({}))
    monkeypatch.setattr(crawler_module, "DomainCrawler", FakeCrawler)

    results = asyncio.run(
        crawl_domains(["b.com", "broken.com", "a.com", "https://b.com/about"], Settings())
    )

    assert [str(item.website_url) for item in results] == [
        "https://b.com/",
        "https://broken.com/",
        "https://a.com/",
    ]
    assert results[1].pages[0].error == "RuntimeError: a bug"


@pytest.mark.parametrize(
    "fields",
    [
        {"outcome": "success", "error": None, "html": ""},
        {"outcome": "success", "error": "HTTP 500", "html": "<html></html>"},
        {"outcome": "timeout", "error": None, "html": ""},
        {"outcome": "timeout", "error": "Timeout", "html": "<html></html>"},
    ],
)
def test_contradictory_page_result_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="either html"):
        PageResult(url=HOME, attempts=1, **fields)


def test_each_company_is_processed_as_soon_as_its_crawl_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class FakeCrawler:
        def __init__(self, homepage: str, *_: object) -> None:
            self.homepage = homepage

        async def run(self) -> CrawlResult:
            events.append(f"crawl {self.homepage}")
            return CrawlResult(website_url=self.homepage, pages=[])

    def process(result: CrawlResult) -> str:
        events.append(f"process {result.website_url}")
        return str(result.website_url)

    monkeypatch.setattr(crawler_module, "BrowserClient", lambda _: SharedBrowser({}))
    monkeypatch.setattr(crawler_module, "DomainCrawler", FakeCrawler)

    settings = Settings(max_concurrent_domains=1)
    processed = asyncio.run(crawl_and_process(["a.com", "b.com"], settings, process, process))

    assert processed == ["https://a.com/", "https://b.com/"]
    assert events == [
        "crawl https://a.com/",
        "process https://a.com/",
        "crawl https://b.com/",
        "process https://b.com/",
    ]


class HomepageCrawler:
    """Finds a homepage and a missing page on every site."""

    def __init__(self, homepage: str, *_: object) -> None:
        self.homepage = homepage

    async def run(self) -> CrawlResult:
        loaded = PageResult(
            url=self.homepage, outcome="success", status_code=200, attempts=1, html="<p>"
        )
        missing = PageResult(
            url=f"{self.homepage}team", outcome="http_error", error="HTTP 404", attempts=1
        )
        return CrawlResult(website_url=self.homepage, pages=[loaded, missing])


def test_failed_preparation_is_not_repeated_and_does_not_affect_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    processed: list[str] = []

    def process(result: CrawlResult) -> CompanyDocument:
        processed.append(str(result.website_url))
        if "broken" in processed[-1]:  # Every time, whatever the crawl looks like.
            raise RuntimeError("secret page content")
        return prepare_company(result, Settings())

    monkeypatch.setattr(crawler_module, "BrowserClient", lambda _: SharedBrowser({}))
    monkeypatch.setattr(crawler_module, "DomainCrawler", HomepageCrawler)

    domains = ["a.com", "broken.com", "b.com"]
    with caplog.at_level(logging.INFO):
        first, broken, last = asyncio.run(
            crawl_and_process(domains, Settings(), process, failed_document)
        )

    assert sorted(processed) == ["https://a.com/", "https://b.com/", "https://broken.com/"]
    for document in (first, last):
        assert document.crawl_metadata.processing_status is ProcessingStatus.PARTIAL
        assert len(document.pages) == 1
    crawl = broken.crawl_metadata
    assert crawl.processing_status is ProcessingStatus.FAILED
    assert [str(url) for url in crawl.pages_visited] == [
        "https://broken.com/",
        "https://broken.com/team",
    ]
    assert [str(url) for url in crawl.successful_pages] == ["https://broken.com/"]
    assert broken.pages == []
    assert "preparation_crashed url=https://broken.com/ error=RuntimeError" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("stop", [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
def test_request_to_stop_is_not_treated_as_a_failure(
    monkeypatch: pytest.MonkeyPatch, stop: type[BaseException]
) -> None:
    failures: list[CrawlResult] = []

    def process(_: CrawlResult) -> None:
        raise stop

    monkeypatch.setattr(crawler_module, "BrowserClient", lambda _: SharedBrowser({}))
    monkeypatch.setattr(crawler_module, "DomainCrawler", HomepageCrawler)

    with pytest.raises(stop):
        asyncio.run(crawl_and_process(["a.com"], Settings(), process, failures.append))
    assert failures == []


def test_text_of_a_page_is_not_logged_with_its_problem(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        crawl = Crawl(
            {
                "/": home("/about", "/team"),
                "/about": page(f"{HOME}about", title="Not found: secret title"),
                "/team": ValueError("secret page content"),
            }
        )

    assert crawl.outcomes == {"/": "success", "/about": "no_content", "/team": "error"}
    assert "page_crashed url=https://acme.com/team error=ValueError" in caplog.text
    assert "secret" not in caplog.text
