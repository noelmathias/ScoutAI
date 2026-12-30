"""Tests for the crawler, using a simulated browser and robots.txt server."""

import asyncio
import logging
import ssl
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from app import crawler as crawler_module
from app.browser import Link, PageLoadError, PageTimeoutError, RenderedPage
from app.config import Settings
from app.content_extractor import prepare_company, prepare_page
from app.crawler import (
    DomainCrawler,
    Frontier,
    crawl_and_process,
    crawl_domains,
    failed_document,
    judge_page,
)
from app.schemas import (
    AgentTool,
    CompanyDocument,
    CrawlResult,
    InformationNeed,
    NavigationLog,
    PageOutcome,
    PageResult,
    ProcessingStatus,
    Rendering,
    StopReason,
)
from app.search import SearchError, SearchHit

HOME = "https://acme.com/"
TEXT = "Acme makes scheduling software that small clinics use every day. " * 3


def page(
    url: str,
    links: Iterable[str] = (),
    status: int | None = 200,
    title: str = "Acme",
    text: str = TEXT,
    body: str | None = None,
) -> RenderedPage:
    """Return a rendered page. Links are paths or full URLs, and ``body`` is HTML."""
    return RenderedPage(
        url=url,
        status_code=status,
        title=title,
        text=text,
        html=f"<html>{text if body is None else body}</html>",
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

    def __init__(
        self, site: dict[str, Any], robots: str = "", search: Any = None, **settings: Any
    ) -> None:
        self.browser = FakeBrowser(site)
        self.search = search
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
            crawler = DomainCrawler(HOME, self.browser, http, settings, sleep, self.search)
            return await crawler.run()

    @property
    def navigation(self) -> NavigationLog:
        assert self.result.navigation is not None
        return self.result.navigation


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
    ("unreachable", "visited", "stopped"),
    [
        ("eu.acme.com", [HOME, f"{HOME}about", f"{HOME}contact"], StopReason.NOTHING_LEFT),
        ("acme.com", [], StopReason.HOMEPAGE_UNAVAILABLE),
    ],
)
def test_tls_error_for_robots_txt_only_affects_its_own_host(
    unreachable: str, visited: list[str], stopped: StopReason
) -> None:
    links = home("https://eu.acme.com/team", "/about", "/contact")
    browser = FakeBrowser({"/": links, **ok("/about", "/contact")})
    asked = set()

    def robots(request: httpx.Request) -> httpx.Response:
        asked.add(request.url.host)
        if request.url.host == unreachable:
            raise ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] bad record mac")
        return httpx.Response(200, text="")

    async def no_sleep(_: float) -> None:
        pass

    async def run() -> CrawlResult:
        async with httpx.AsyncClient(transport=httpx.MockTransport(robots)) as http:
            settings = Settings(max_concurrent_pages=1, crawl_delay_ms=0)
            return await DomainCrawler(HOME, browser, http, settings, no_sleep).run()

    result = asyncio.run(run())

    assert unreachable in asked
    assert sorted(browser.requests) == visited  # Without its rules, a host is not crawled.
    assert result.navigation is not None and result.navigation.stop_reason is stopped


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


def test_empty_page_says_that_waiting_did_not_help() -> None:
    empty = replace(page(f"{HOME}about", text=""), rendering=Rendering.MISSING)

    crawl = Crawl({"/": home("/about"), "/about": empty})

    result = crawl.result.pages[1]
    assert (result.outcome, result.attempts, result.rendering) == ("no_content", 1, "missing")
    assert result.error and "even after a longer wait" in result.error


def test_page_with_only_a_menu_stays_usable_but_is_marked() -> None:
    menu = replace(home("/about"), rendering=Rendering.MISSING)
    late = replace(page(f"{HOME}about"), rendering=Rendering.LATE)

    crawl = Crawl({"/": menu, "/about": late})

    assert crawl.outcomes == {"/": "success", "/about": "success"}  # Its links are followed.
    assert [item.rendering for item in crawl.result.pages] == ["missing", "late"]
    document = prepare_company(crawl.result, Settings())
    warnings = {str(item.source_url): item.warnings for item in document.pages}
    assert any("still missing" in warning for warning in warnings[HOME])
    assert not any("still missing" in warning for warning in warnings[f"{HOME}about"])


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


def too_many_requests(path: str, retry_after: str | None = None) -> RenderedPage:
    return replace(page(HOME.rstrip("/") + path, status=429), retry_after=retry_after)


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [("7", 7), (None, 5), ("soon", 5), ("0", 0), ("Wed, 21 Oct 2015 07:28:00 GMT", 0)],
)
def test_site_that_asks_for_a_pause_gets_it(retry_after: str | None, expected: float) -> None:
    crawl = Crawl({"/": [too_many_requests("/", retry_after), home()]}, crawl_delay_ms=0)

    assert crawl.outcomes == {"/": "success"}
    assert crawl.result.pages[0].attempts == 2
    assert crawl.pauses == ([pytest.approx(expected, abs=0.2)] if expected else [])


def test_page_that_stays_refused_is_tried_twice() -> None:
    crawl = Crawl({"/": too_many_requests("/")}, max_page_attempts=5)

    assert (crawl.outcomes, len(crawl.browser.requests)) == ({"/": "blocked"}, 2)


def test_number_of_pauses_is_limited() -> None:
    paths = ["/about", "/team", "/contact", "/pricing"]
    site = {"/": home(*paths), **{path: too_many_requests(path) for path in paths}}

    crawl = Crawl(site, max_concurrent_pages=1, crawl_delay_ms=0)

    assert len(crawl.browser.requests) == 1 + len(paths) + 2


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
        too_many_requests("/", "3600"),  # Asks for more time than the crawler has.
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


def test_page_that_redirects_to_a_forbidden_one_is_not_used() -> None:
    crawl = Crawl(
        {"/": home("/about", "/team"), "/about": page(f"{HOME}private/x"), **ok("/team")},
        robots="User-agent: *\nDisallow: /private",
    )

    assert crawl.outcomes == {"/": "success", "/about": "disallowed", "/team": "success"}


# --- Navigation --------------------------------------------------------------


class FakeSearch:
    """Answers queries that contain a certain text. Everything else has no results."""

    def __init__(self, answers: dict[str, list[SearchHit] | Exception] | Exception) -> None:
        self.answers = answers
        self.queries: list[str] = []

    async def search(self, query: str) -> list[SearchHit]:
        self.queries.append(query)
        if isinstance(self.answers, Exception):
            raise self.answers
        for text, answer in self.answers.items():
            if text in query:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return []


def article(name: str, title: str) -> str:
    return f"<main><h1>News</h1><p>{TEXT}</p><p>{name}, {title} of Acme, wrote this.</p></main>"


COMPLETE = """<main><h1>About Acme</h1>
<p>Acme is a calendar for schools, banks and hotels.</p>
<p>Write to a@acme.com, b@acme.com or c@acme.com.</p>
<h2>Leadership</h2>""" + "".join(
    f'<h4>{name}</h4><p>CTO</p><p><a href="https://www.linkedin.com/in/{number}x">{name}</a></p>'
    for number, name in enumerate(["Jane Doe", "John Roe", "Mia Wong"])
)


def test_crawl_ends_when_nothing_is_missing() -> None:
    links = ["/about", "/pricing", "/customers", "/careers"]
    crawl = Crawl(
        {"/": home(*links), "/about": page(f"{HOME}about", body=COMPLETE), **ok(*links[1:])},
        search=(search := FakeSearch({})),
        max_concurrent_pages=1,
    )

    assert crawl.browser.requests == [HOME, f"{HOME}about"]
    assert search.queries == []
    assert crawl.navigation.stop_reason is StopReason.REQUIREMENTS_MET
    assert crawl.navigation.missing == []


def test_leader_in_an_unlinked_article_is_found_with_a_search() -> None:
    snippet = "Acme CEO Jane Doe tells how it began"
    hit = SearchHit("Why we started Acme", f"{HOME}blog/start?utm_source=g", snippet)
    crawl = Crawl(
        {
            "/": home("/team", "/careers"),
            **ok("/team"),
            "/blog/start": page(f"{HOME}blog/start", body=article("Jane Doe", "CEO")),
        },
        search=(search := FakeSearch({"site:acme.com (founder": [hit]})),
        max_concurrent_pages=1,
    )

    # The website's own links come first.
    paths = ["", "team", "careers", "blog/start"]
    assert crawl.browser.requests == [f"{HOME}{path}" for path in paths]
    assert search.queries[0].startswith("site:acme.com (founder")
    actions = crawl.navigation.actions
    assert [a.tool for a in actions[:6]] == [
        *[AgentTool.VISIT_PAGE] * 3,
        *[AgentTool.SEARCH_GOOGLE] * 2,
        AgentTool.VISIT_PAGE,
    ]
    assert actions[3].new_links == 1 and actions[3].outcome == "1 results"
    assert "leadership: Jane Doe, CEO" in actions[5].found
    assert InformationNeed.LINKEDIN_PROFILES not in actions[4].missing
    assert InformationNeed.LINKEDIN_PROFILES in actions[5].missing
    assert any(query.startswith('site:linkedin.com/in "Jane Doe"') for query in search.queries)
    assert crawl.navigation.search_results[0].title == "Why we started Acme"


@pytest.mark.parametrize("max_pages", [1, 3, 5, 8])
def test_search_never_takes_the_place_of_a_page_of_the_website(max_pages: int) -> None:
    paths = ["/about", "/team", "/contact", "/pricing", "/careers", "/customers"]
    posts = [f"/blog/{n}" for n in range(9)]
    site = {"/": home(*paths), **ok(*paths, *posts)}
    hits = [SearchHit("The founders of Acme", f"{HOME}{path[1:]}", "") for path in posts]

    alone = Crawl(site, max_pages_per_domain=max_pages)
    searching = Crawl(site, search=FakeSearch({"site:acme": hits}), max_pages_per_domain=max_pages)

    before = alone.browser.requests
    assert searching.browser.requests[: len(before)] == before
    assert 0 < len(searching.browser.requests) - len(before) <= 3
    assert all("/blog/" in url for url in searching.browser.requests[len(before) :])


def test_pages_found_by_a_search_are_marked() -> None:
    hit = SearchHit("Meet Jane Doe, Acme's New CTO", f"{HOME}blog/jane", "")

    crawl = Crawl(
        {"/": home("/team"), **ok("/team", "/blog/jane")}, search=FakeSearch({"founder": [hit]})
    )

    marked = {str(p.url): p.found_by_search for p in crawl.result.pages}
    assert marked == {HOME: False, f"{HOME}team": False, f"{HOME}blog/jane": True}


def test_announced_executive_is_found_with_a_search() -> None:
    text = "Acme is excited to welcome Jane Doe as its SVP of Engineering."
    hit = SearchHit("Meet Jane Doe, Acme's New SVP of Engineering", f"{HOME}blog/jane", "")
    post = page(f"{HOME}blog/jane", body=f"<main><h1>News</h1><p>{TEXT}</p><p>{text}</p></main>")

    crawl = Crawl({"/": home(), "/blog/jane": post}, search=FakeSearch({"VP of": [hit]}))

    found = [text for action in crawl.navigation.actions for text in action.found]
    assert "leadership: Jane Doe, SVP of Engineering" in found


def test_leader_is_found_through_the_blog_without_a_search() -> None:
    blog = replace(
        page(f"{HOME}blog"),
        links=(
            Link(f"{HOME}blog/release-2", "What is new in 2.0"),
            Link(f"{HOME}blog/meet-jane", "Meet Jane Doe, our new SVP of Engineering"),
        ),
    )
    site = {
        "/": replace(home(), links=(Link(f"{HOME}blog", "Blog"), Link(f"{HOME}careers", ""))),
        "/blog": blog,
        "/blog/meet-jane": page(
            f"{HOME}blog/meet-jane", body=article("Jane Doe", "SVP of Engineering")
        ),
        **ok("/careers"),
    }

    crawl = Crawl(site, max_concurrent_pages=1)

    assert crawl.browser.requests == [
        HOME,
        f"{HOME}careers",
        f"{HOME}blog",
        f"{HOME}blog/meet-jane",
    ]
    assert "leadership: Jane Doe, SVP of Engineering" in crawl.navigation.actions[3].found


def paginated_team(address: str, pages: int = 5) -> dict[str, RenderedPage]:
    """Return a site whose team list has one leader on each of its first three pages."""
    people = {1: ("Jane Doe", "CEO"), 2: ("John Roe", "CTO"), 3: ("Ann Poe", "CFO")}
    numbers = tuple(Link(f"{HOME}{address.format(n)}", str(n)) for n in range(1, pages + 1))

    def team(number: int, path: str) -> RenderedPage:
        body = article(*people[number]) if number in people else None
        return replace(page(f"{HOME}{path}", body=body), links=numbers)

    paths = {n: address.format(n) for n in range(2, pages + 1)}
    return {
        "/": home("/team"),
        "/team": team(1, "team"),
        **{f"/{path}": team(n, path) for n, path in paths.items()},
    }


@pytest.mark.parametrize("address", ["team?page={}", "team/page/{}"])
def test_team_list_is_read_for_two_more_pages(address: str) -> None:
    crawl = Crawl(paginated_team(address))

    paths = ["", "team", address.format(2), address.format(3)]
    assert crawl.browser.requests == [HOME + path for path in paths]
    found = [text for action in crawl.navigation.actions for text in action.found]
    assert "leadership: Ann Poe, CFO" in found


def test_next_pages_count_towards_the_page_budget() -> None:
    crawl = Crawl(paginated_team("team?page={}"), max_pages_per_domain=3)

    assert crawl.browser.requests == [HOME, f"{HOME}team", f"{HOME}team?page=2"]


def test_next_page_that_robots_txt_forbids_is_not_loaded() -> None:
    robots = "User-agent: *\nDisallow: /team/page/"
    crawl = Crawl(paginated_team("team/page/{}"), robots=robots)

    assert crawl.browser.requests == [HOME, f"{HOME}team"]


def test_name_from_linkedin_is_looked_for_on_the_website() -> None:
    lead = SearchHit("Jane Doe - CEO - Acme | LinkedIn", "https://linkedin.com/in/janedoe", "")
    post = SearchHit("Hello", f"{HOME}blog/hello", "Written by Jane Doe")
    crawl = Crawl(
        {"/": home(), "/blog/hello": page(f"{HOME}blog/hello", body=article("Jane Doe", "CEO"))},
        search=FakeSearch({"site:linkedin.com/in": [lead], 'site:acme.com "Jane Doe"': [post]}),
    )

    assert crawl.browser.requests == [HOME, f"{HOME}blog/hello"]  # LinkedIn is never loaded.
    found = [text for action in crawl.navigation.actions for text in action.found]
    assert "possible leader: Jane Doe" in found
    assert "leadership: Jane Doe, CEO" in found
    assert InformationNeed.LINKEDIN_PROFILES not in crawl.navigation.missing


def test_nothing_is_visited_or_searched_for_twice() -> None:
    hits = [SearchHit("Our founders", f"{HOME}{path}", "") for path in ("team", "blog/a", "#x")]
    crawl = Crawl(
        {
            "/": home("/team", "/about", "/blog/a"),
            **ok("/team"),
            "/about": page(f"{HOME}about", ["/", "/team", "/about", "/blog/a"]),
            "/blog/a": page(f"{HOME}blog/a", ["/about", "/blog/a?utm_source=x", "/de/team"]),
        },
        search=(search := FakeSearch({"site:": hits})),
        max_searches_per_company=20,
    )

    assert len(crawl.browser.requests) == len(set(crawl.browser.requests)) == 4
    assert len(search.queries) == len(set(search.queries)) == 3


class EndlessSearch(FakeSearch):
    """Finds new pages and new people every time."""

    async def search(self, query: str) -> list[SearchHit]:
        self.queries.append(query)
        n = len(self.queries)
        name = f"Jane {'ABCDEFGHIJKLMNOPQRST'[n]}oe"
        return [
            SearchHit(f"Our founder {name}", f"{HOME}blog/{n}", ""),
            SearchHit(f"{name} - CEO - Acme | LinkedIn", f"https://linkedin.com/in/x{n}", ""),
        ]


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"max_navigation_steps": 6, "max_searches_per_company": 20}, StopReason.STEP_BUDGET),
        ({"max_pages_per_domain": 4, "max_searches_per_company": 20}, StopReason.PAGE_BUDGET),
        (
            {"max_search_pages_per_company": 1, "max_searches_per_company": 20},
            StopReason.PAGE_BUDGET,
        ),
        ({"max_searches_per_company": 2}, StopReason.SEARCH_BUDGET),
    ],
)
def test_crawl_ends_with_the_first_budget_that_is_used_up(
    settings: dict[str, int], reason: StopReason
) -> None:
    crawl = Crawl({"/": home()}, search=(search := EndlessSearch({})), **settings)

    assert crawl.navigation.stop_reason is reason
    assert crawl.navigation.actions[-1].step <= settings.get("max_navigation_steps", 60)
    found = [url for url in crawl.browser.requests if "/blog/" in url]
    assert len(found) <= settings.get("max_search_pages_per_company", 3)
    assert len(crawl.browser.requests) - len(found) <= settings.get("max_pages_per_domain", 8)
    assert len(search.queries) <= settings["max_searches_per_company"]


def test_crawl_ends_when_the_time_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([0, 1, 299, 301])
    monkeypatch.setattr(crawler_module, "monotonic", lambda: next(times))
    paths = ["/about", "/team", "/contact", "/pricing"]

    crawl = Crawl({"/": home(*paths), **ok(*paths)}, max_concurrent_pages=1)

    assert crawl.navigation.stop_reason is StopReason.TIME_BUDGET
    assert len(crawl.browser.requests) == 3


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        (SearchError("The search quota is used up"), "The search quota is used up"),
        (ValueError("https://serpapi.com?api_key=secret"), "Unexpected problem: ValueError"),
    ],
)
def test_crawl_goes_on_without_a_search_that_fails(
    problem: Exception, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    site = {"/": home("/pricing", "/careers"), **ok("/pricing", "/careers")}

    with caplog.at_level(logging.DEBUG):
        crawl = Crawl(site, search=(search := FakeSearch(problem)))

    assert len(search.queries) == 1
    assert crawl.outcomes == Crawl(site).outcomes == dict.fromkeys(crawl.outcomes, "success")
    [action] = [a for a in crawl.navigation.actions if a.tool is AgentTool.SEARCH_GOOGLE]
    assert (action.outcome, action.new_links) == (message, 0)
    assert "search_failed" in caplog.text and "secret" not in caplog.text


def test_problem_with_reading_a_page_does_not_end_the_crawl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def prepare(result: PageResult, _: Settings) -> Any:
        if result.url.path == "/about":
            raise RuntimeError("a bug")
        return prepare_page(result, _)

    monkeypatch.setattr(crawler_module, "prepare_page", prepare)
    crawl = Crawl({"/": home("/about"), "/about": page(f"{HOME}about", ["/team"]), **ok("/team")})

    assert list(crawl.outcomes) == ["/", "/about", "/team"]


def test_problem_with_the_planner_keeps_the_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(crawler_module.Planner, "next_step", fail)
    crawl = Crawl({"/": home("/about")})

    assert crawl.outcomes == {"/": "success"}
    assert crawl.navigation.stop_reason is StopReason.ERROR


def test_nothing_is_searched_for_if_the_homepage_does_not_load() -> None:
    crawl = Crawl({"/": page(HOME, status=403)}, search=(search := FakeSearch({})))

    assert search.queries == []
    assert crawl.navigation.stop_reason is StopReason.HOMEPAGE_UNAVAILABLE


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


# --- Pages for one group of customers each -----------------------------------

GROUPS = [f"/solutions/{name}" for name in ("startups", "healthcare", "agencies", "ai-agents")]
ESSENTIAL = ["/about", "/team", "/contact", "/pricing"]


@pytest.mark.parametrize("max_pages", [1, 3, 5, 8])
def test_audience_pages_never_take_the_place_of_another_page(max_pages: int) -> None:
    # The menu names them before everything else.
    site = {"/": home(*GROUPS, *ESSENTIAL), **ok(*GROUPS, *ESSENTIAL)}
    limits = {"max_pages_per_domain": max_pages}

    alone = Crawl(site, **limits, max_audience_pages_per_company=0).browser.requests
    crawl = Crawl(site, **limits, max_audience_pages_per_company=2)

    requests = crawl.browser.requests
    assert requests[: len(alone)] == alone
    marked = [str(page.url) for page in crawl.result.pages if page.for_audience]
    assert marked == requests[len(alone) :]
    assert len(marked) == 2 and all("/solutions/" in url for url in marked)
    if max_pages > len(ESSENTIAL):
        assert {f"{HOME}{path[1:]}" for path in ESSENTIAL} <= set(alone)


def test_audience_pages_are_not_visited_if_the_website_names_enough_groups() -> None:
    text = "Acme is made for developers, designers, marketers and recruiters."
    start = replace(home(*GROUPS), html=f"<main><h1>Acme</h1><p>{TEXT}</p><p>{text}</p></main>")

    crawl = Crawl({"/": start, **ok(*GROUPS)})

    assert not any(page.for_audience for page in crawl.result.pages)


def test_audience_pages_obey_robots_and_their_failures_stay_with_them() -> None:
    site = {"/": home(*GROUPS, "/about"), **ok("/about", *GROUPS[1:])}
    limits = {"max_pages_per_domain": 2, "llm_max_attempts": 1}

    crawl = Crawl(site, robots="User-agent: *\nDisallow: /solutions/healthcare", **limits)

    pages = {str(page.url): page for page in crawl.result.pages}
    assert f"{HOME}solutions/healthcare" not in crawl.browser.requests
    failed = pages[f"{HOME}solutions/startups"]
    assert failed.for_audience and failed.outcome is not PageOutcome.SUCCESS
    for path in ("", "about", "solutions/agencies", "solutions/ai-agents"):
        assert pages[f"{HOME}{path}"].outcome is PageOutcome.SUCCESS
    # The failure can be seen, but does not make the crawl incomplete.
    metadata = crawl.result.metadata()
    assert metadata.processing_status is ProcessingStatus.COMPLETED
    assert failed.url in metadata.pages_visited and failed.url in metadata.optional_pages
    assert failed.url not in metadata.successful_pages
    [action] = [a for a in crawl.navigation.actions if a.target == str(failed.url)]
    assert action.outcome == failed.outcome.value


def test_failure_of_a_required_page_is_not_hidden_by_optional_ones() -> None:
    site = {"/": home("/pricing", *GROUPS), **ok(*GROUPS)}

    metadata = Crawl(site, max_pages_per_domain=2).result.metadata()

    assert metadata.processing_status is ProcessingStatus.PARTIAL
    assert metadata.required_pages == (1, 2)


def test_optional_page_that_leads_to_a_failed_one_does_not_replace_it() -> None:
    site = {"/": home("/pricing", "/for/startups"), "/for/startups": page(f"{HOME}pricing")}

    result = Crawl(site).result

    assert result.metadata().processing_status is ProcessingStatus.PARTIAL
    [pricing] = [p for p in result.pages if str(p.url) == f"{HOME}pricing"]
    assert pricing.outcome is not PageOutcome.SUCCESS and not pricing.for_audience


@pytest.mark.parametrize("limit", [0, 8])
def test_audience_pages_do_not_change_the_number_of_new_links(limit: int) -> None:
    site = {"/": home("/about", "/for/startups", "/for/banks"), **ok("/about")}

    crawl = Crawl(site, max_audience_pages_per_company=limit)

    assert crawl.navigation.actions[0].new_links == 1


def test_links_of_audience_pages_are_not_followed() -> None:
    group = replace(page(f"{HOME}for/startups"), links=(Link(f"{HOME}team", "Team"),))
    site = {"/": home("/for/startups"), "/for/startups": group, **ok("/team")}

    crawl = Crawl(site)

    assert crawl.browser.requests == [HOME, f"{HOME}for/startups"]
