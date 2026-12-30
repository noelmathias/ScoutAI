"""Tests for robots.txt handling, using a simulated server."""

import asyncio
import ssl
from collections.abc import Callable

import httpx
import pytest

from app.robots import RobotsPolicy

BOT = "CompanyInfoCrawler"


async def no_sleep(_: float) -> None:
    pass


def check(url: str, handler: Callable[[httpx.Request], httpx.Response]) -> tuple[bool, float]:
    """Return whether the URL is allowed, and the requested crawl delay."""

    async def run() -> tuple[bool, float]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            robots = RobotsPolicy(http, BOT, attempts=2, sleep=no_sleep)
            return await robots.is_allowed(url), await robots.crawl_delay(url)

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("rules", "path", "allowed"),
    [
        ("", "/about", True),
        ("User-agent: *\nDisallow: /", "/about", False),
        ("User-agent: *\nDisallow: /private", "/about", True),
        ("User-agent: *\nDisallow: /private", "/private/team", False),
        # The next two are real rules that the standard library's parser gets wrong.
        ("User-agent: *\nAllow: /\nDisallow: /keystatic/", "/keystatic/x", False),
        ("User-agent: *\nDisallow: /*/run/create", "/acme/run/create", False),
        (f"User-agent: {BOT}\nDisallow: /\n\nUser-agent: *\nAllow: /", "/about", False),
        ("User-agent: OtherBot\nDisallow: /", "/about", True),
    ],
)
def test_rules_are_followed(rules: str, path: str, allowed: bool) -> None:
    result = check(f"https://acme.com{path}", lambda _: httpx.Response(200, text=rules))

    assert result == (allowed, 0.0)


def test_crawl_delay_is_read() -> None:
    rules = "User-agent: *\nCrawl-delay: 2.5"

    assert check("https://acme.com/", lambda _: httpx.Response(200, text=rules)) == (True, 2.5)


@pytest.mark.parametrize(("status", "allowed"), [(404, True), (403, True), (500, False), (429, False)])
def test_missing_rules_allow_and_unavailable_rules_refuse(status: int, allowed: bool) -> None:
    response = httpx.Response(status, text="User-agent: *\nDisallow: /")

    assert check("https://acme.com/", lambda _: response)[0] is allowed


TLS_ERROR = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] ssl/tls alert bad record mac")


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("connection refused"), TLS_ERROR, ConnectionResetError("reset")]
)
def test_unreachable_server_is_retried_then_refused(error: Exception) -> None:
    requests: list[str] = []

    def fail(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        raise error

    assert check("https://acme.com/about", fail) == (False, 0.0)
    assert requests == ["https://acme.com/robots.txt"] * 2


def test_rules_that_load_after_a_tls_error_are_followed() -> None:
    answers = [TLS_ERROR, httpx.Response(200, text="User-agent: *\nDisallow: /private")] * 2

    def handler(_: httpx.Request) -> httpx.Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert check("https://acme.com/about", handler)[0] is True
    assert check("https://acme.com/private", handler)[0] is False


def test_rules_are_fetched_once_per_host() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.host)
        return httpx.Response(200, text="")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            robots = RobotsPolicy(http, BOT, attempts=2, sleep=no_sleep)
            for url in ("https://acme.com/a", "https://acme.com/b", "https://eu.acme.com/a"):
                await robots.is_allowed(url)

    asyncio.run(run())

    assert requests == ["acme.com", "eu.acme.com"]
