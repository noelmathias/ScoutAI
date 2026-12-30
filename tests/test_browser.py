"""Tests for the browser client, using a simulated Playwright."""

import asyncio
from typing import Any

import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from app import browser as browser_module
from app.browser import (
    BOT_NAME,
    BrowserClient,
    BrowserLaunchError,
    Link,
    PageLoadError,
    PageTimeoutError,
)
from app.config import Settings


class FakePage:
    """A page whose steps can be made to fail or hang."""

    def __init__(self, fakes: "FakePlaywright") -> None:
        self.fakes = fakes
        self.url = "about:blank"
        self.browser_number = fakes.launches

    async def goto(self, url: str, wait_until: str) -> Any:
        self.fakes.open_pages += 1
        self.fakes.most_open_pages = max(self.fakes.most_open_pages, self.fakes.open_pages)
        await asyncio.sleep(0.01)
        if self.fakes.goto_error:
            raise self.fakes.goto_error
        if self.browser_number <= self.fakes.crashes:
            raise PlaywrightError("Target page, context or browser has been closed")
        self.url = f"{url}?redirected"
        return type("Response", (), {"status": self.fakes.status, "headers": self.fakes.headers})()

    async def wait_for_load_state(self, state: str, timeout: float) -> None:
        self.fakes.render_waits.append(timeout)
        raise PlaywrightTimeoutError("the page never went quiet")

    async def evaluate(self, script: str) -> Any:
        if self.fakes.hang_when_reading:
            await asyncio.sleep(60)
        if script == browser_module._MEASURE_CONTENT:
            lengths = self.fakes.content_lengths
            self.fakes.content_checks += 1
            length = lengths.pop(0) if len(lengths) > 1 else lengths[0]
            if isinstance(length, Exception):
                raise length
            return length
        return {"title": "Acme", "text": "Some text"}

    def locator(self, selector: str) -> "FakePage":
        return self

    async def evaluate_all(self, script: str) -> list[list[str]]:
        return [["https://acme.com/about", "About"]]

    async def content(self) -> str:
        return "<html></html>"

    async def close(self) -> None:
        self.fakes.open_pages -= 1
        self.fakes.closed.append("page")


class FakePlaywright:
    """Stands in for the driver, the browser type, the browser and the context."""

    version = "1.0"

    def __init__(self) -> None:
        self.closed: list[str] = []
        self.open_pages = self.most_open_pages = 0
        self.render_waits: list[float] = []
        self.goto_error: Exception | None = None
        self.launch_error: Exception | None = None
        self.context_close_error: Exception | None = None
        self.hang_when_reading = False
        self.status = 200
        self.headers: dict[str, str] = {}
        self.launches = 0
        self.crashes = 0  # So many of the browsers crash while they load a page.
        self.content_lengths: list[Any] = [500]  # One for each check; the last one stays.
        self.content_checks = 0
        self.context_options: dict[str, Any] = {}
        self.timeouts: dict[str, float] = {}
        self.route_handler: Any = None
        self.chromium = self

    async def start(self) -> "FakePlaywright":
        return self

    async def launch(self, headless: bool) -> Any:
        if self.launch_error:
            raise self.launch_error
        fakes = self
        self.launches += 1

        class FakeBrowser:
            version = "1.0"
            number = self.launches

            def is_connected(self) -> bool:
                return self.number > fakes.crashes

            async def new_context(self, **options: Any) -> FakePlaywright:
                fakes.context_options = options
                return fakes

            async def close(self) -> None:
                fakes.closed.append("browser")

        return FakeBrowser()

    def set_default_navigation_timeout(self, timeout: float) -> None:
        self.timeouts["navigation"] = timeout

    def set_default_timeout(self, timeout: float) -> None:
        self.timeouts["default"] = timeout

    async def route(self, pattern: str, handler: Any) -> None:
        self.route_handler = handler

    async def new_page(self) -> FakePage:
        return FakePage(self)

    async def close(self) -> None:
        self.closed.append("context")
        if self.context_close_error:
            raise self.context_close_error

    async def stop(self) -> None:
        self.closed.append("driver")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> FakePlaywright:
    fake = FakePlaywright()
    monkeypatch.setattr(browser_module, "async_playwright", lambda: fake)
    return fake


def load(*urls: str, **settings: Any) -> list[Any]:
    """Load the URLs in parallel and return each page or exception."""

    async def run() -> list[Any]:
        async with BrowserClient(Settings(**settings)) as client:
            return await asyncio.gather(*map(client.load, urls), return_exceptions=True)

    return asyncio.run(run())


def test_page_is_read_after_redirects_even_if_it_never_goes_quiet(fakes: FakePlaywright) -> None:
    [page] = load("https://acme.com/", render_wait_ms=1500)

    assert (page.url, page.status_code) == ("https://acme.com/?redirected", 200)
    assert (page.title, page.text, page.html) == ("Acme", "Some text", "<html></html>")
    assert page.links == (Link("https://acme.com/about", "About"),)
    assert fakes.render_waits == [1500]


def test_crashed_browser_is_started_again_once_for_all_pages(fakes: FakePlaywright) -> None:
    fakes.crashes = 1

    pages = load("https://acme.com/a", "https://acme.com/b", "https://acme.com/c")

    assert [page.status_code for page in pages] == [200, 200, 200]
    assert fakes.launches == 2


def test_browser_that_keeps_crashing_is_given_up(fakes: FakePlaywright) -> None:
    fakes.crashes = 99

    async def run() -> list[Any]:
        async with BrowserClient(Settings()) as client:
            return [
                await asyncio.gather(client.load("https://acme.com/"), return_exceptions=True)
                for _ in range(4)
            ]

    results = asyncio.run(run())

    assert all(type(error) is PageLoadError for [error] in results)
    assert fakes.launches == 3


def test_failed_restart_is_a_page_problem(fakes: FakePlaywright) -> None:
    fakes.crashes = 1

    async def run() -> list[Any]:
        async with BrowserClient(Settings()) as client:
            fakes.launch_error = PlaywrightError("no memory")
            return await asyncio.gather(client.load("https://acme.com/"), return_exceptions=True)

    [error] = asyncio.run(run())

    assert type(error) is PageLoadError and "has been closed" in str(error)


def test_retry_after_is_passed_on(fakes: FakePlaywright) -> None:
    fakes.status, fakes.headers = 429, {"retry-after": "7"}

    [page] = load("https://acme.com/")

    assert (page.status_code, page.retry_after) == (429, "7")


@pytest.mark.parametrize(
    ("lengths", "expected"),
    [
        ([500], None),
        ([500, 900, 900], None),  # Still growing at first.
        ([0, 0, 0, 0, 500, 500], "late"),
        ([20, 500], "late"),  # A few words are not the content yet.
        ([PlaywrightError("Execution context was destroyed"), 500], "late"),
        ([0], "missing"),
    ],
)
def test_page_is_read_once_its_content_is_there(
    fakes: FakePlaywright, monkeypatch: pytest.MonkeyPatch, lengths: list[Any], expected: str
) -> None:
    monkeypatch.setattr(browser_module, "CONTENT_CHECK_SECONDS", 0.001)
    fakes.content_lengths = lengths

    [page] = load("https://acme.com/", render_retry_ms=100)

    assert page.rendering == expected


def test_page_that_never_stops_changing_is_read_soon(
    fakes: FakePlaywright, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(browser_module, "CONTENT_CHECK_SECONDS", 0.01)
    monkeypatch.setattr(browser_module, "MAX_SETTLE_SECONDS", 0.1)
    fakes.content_lengths = [100 * 2**number for number in range(200)]

    [page] = load("https://acme.com/")

    assert page.rendering is None
    assert fakes.content_checks < 20


def test_error_page_is_not_waited_for(fakes: FakePlaywright) -> None:
    fakes.status, fakes.content_lengths = 404, [0]

    [page] = load("https://acme.com/")

    assert (page.status_code, page.rendering, fakes.content_checks) == (404, None, 0)


def test_settings_reach_the_browser(fakes: FakePlaywright) -> None:
    load(navigation_timeout_ms=2000, browser_timeout_ms=4000)

    assert fakes.timeouts == {"navigation": 2000, "default": 4000}
    assert BOT_NAME in fakes.context_options["user_agent"]


def test_everything_is_closed_even_if_one_step_fails(fakes: FakePlaywright) -> None:
    fakes.context_close_error = PlaywrightError("already closed")

    load("https://acme.com/")

    assert fakes.closed == ["page", "context", "browser", "driver"]


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (PlaywrightTimeoutError("Timeout 1000ms exceeded.\nCall log:\n..."), PageTimeoutError),
        (PlaywrightError("net::ERR_CONNECTION_RESET\nCall log:\n..."), PageLoadError),
    ],
)
def test_navigation_error_is_translated_and_the_page_closed(
    fakes: FakePlaywright, raised: Exception, expected: type[Exception]
) -> None:
    fakes.goto_error = raised

    [error] = load("https://acme.com/")

    assert type(error) is expected
    assert str(error) == str(raised).splitlines()[0]
    assert fakes.closed[0] == "page"


def test_page_that_hangs_while_being_read_times_out(fakes: FakePlaywright) -> None:
    fakes.hang_when_reading = True

    [error] = load("https://acme.com/", browser_timeout_ms=1000)

    assert type(error) is PageTimeoutError
    assert fakes.closed[0] == "page"


def test_open_pages_are_limited(fakes: FakePlaywright) -> None:
    load(*(f"https://acme.com/{number}" for number in range(6)), max_concurrent_pages=2)

    assert fakes.most_open_pages == 2
    assert fakes.open_pages == 0


def test_launch_failure_explains_the_fix_and_stops_the_driver(fakes: FakePlaywright) -> None:
    fakes.launch_error = PlaywrightError("Executable doesn't exist at C:\\x")

    with pytest.raises(BrowserLaunchError, match="playwright install --only-shell chromium"):
        load("https://acme.com/")

    assert fakes.closed == ["driver"]


@pytest.mark.parametrize(
    ("resource_type", "action"),
    [("image", "abort"), ("font", "abort"), ("document", "continue"), ("script", "continue")],
)
def test_heavy_resources_are_not_downloaded(
    fakes: FakePlaywright, resource_type: str, action: str
) -> None:
    actions: list[str] = []

    class FakeRoute:
        request = type("Request", (), {"resource_type": resource_type})()

        async def abort(self) -> None:
            actions.append("abort")

        async def continue_(self) -> None:
            actions.append("continue")

    load()
    asyncio.run(fakes.route_handler(FakeRoute()))

    assert actions == [action]


def test_client_must_be_opened_first() -> None:
    with pytest.raises(RuntimeError, match="context manager"):
        asyncio.run(BrowserClient(Settings()).load("https://acme.com/"))
