"""Tests for the search provider, with a simulated SerpApi server. Nothing goes online."""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.schemas import SearchSource
from app.search import (
    SEARCH_ATTEMPTS,
    SearchError,
    SearchHit,
    SearchUnavailableError,
    SerpApiProvider,
    normalize_results,
    open_search,
)

KEY = "secret-key-1234567890"


def reply(*results: Any, status: str = "Success", **fields: Any) -> httpx.Response:
    body = {"search_metadata": {"status": status}, "organic_results": list(results), **fields}
    return httpx.Response(200, json=body)


def result(link: str = "https://acme.com/team", **fields: Any) -> dict[str, Any]:
    return {"position": 1, "title": "Team", "link": link, "snippet": "Our team"} | fields


class Server:
    """Gives the prepared answers in order, the last one again and again."""

    def __init__(self, *answers: httpx.Response | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        self.pauses: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def run(self, use: Callable[[SerpApiProvider], Any]) -> Any:
        async def sleep(seconds: float) -> None:
            self.pauses.append(seconds)

        async def run() -> Any:
            async with httpx.AsyncClient(transport=httpx.MockTransport(self)) as http:
                return await use(SerpApiProvider(SecretStr(KEY), http, sleep))

        return asyncio.run(run())

    def search(self, query: str = "acme founder") -> list[SearchHit]:
        return self.run(lambda provider: provider.search(query))


def test_request_and_results() -> None:
    server = Server(reply(result(), result("https://acme.com/blog", snippet=None, title="Blog")))

    hits = server.search('site:acme.com "Jane Doe"')

    [request] = server.requests
    assert (request.url.host, request.url.path) == ("serpapi.com", "/search.json")
    assert request.url.params["engine"] == "google"
    assert request.url.params["q"] == 'site:acme.com "Jane Doe"'
    assert request.url.params["api_key"] == KEY
    assert hits == [
        SearchHit("Team", "https://acme.com/team", "Our team"),
        SearchHit("Blog", "https://acme.com/blog", ""),
    ]


def test_no_results_are_not_an_error() -> None:
    message = "Google hasn't returned any results for this query."
    without_list = httpx.Response(
        200, json={"search_metadata": {"status": "Success"}, "error": message}
    )

    assert Server(without_list).search() == []


def test_incomplete_results_are_left_out() -> None:
    broken = [{"title": "No link"}, {"link": "https://acme.com/x"}, "text", None, result(title="")]

    assert len(Server(reply(*broken, result())).search()) == 1


@pytest.mark.parametrize(
    "problem",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.Response(500),
        httpx.Response(503, json={"error": "busy"}),
        reply(status="Error", error="We couldn't get valid results for this search."),
    ],
)
def test_temporary_problem_is_retried(problem: Any) -> None:
    server = Server(problem, reply(result()))

    assert len(server.search()) == 1
    assert (len(server.requests), len(server.pauses)) == (2, 1)


def test_retries_are_bounded_and_wait_longer_each_time() -> None:
    server = Server(httpx.ReadTimeout("slow"))

    with pytest.raises(SearchError, match="did not answer in time"):
        server.search()
    assert len(server.requests) == SEARCH_ATTEMPTS == 3
    assert server.pauses == [1, 2]


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "rejected SERPAPI_API_KEY"), (403, "rejected SERPAPI_API_KEY"), (429, "used up")],
)
def test_rejected_key_or_used_up_quota_ends_searching_for_the_whole_run(
    status: int, message: str
) -> None:
    server = Server(httpx.Response(status, json={"error": "Invalid API key."}))

    async def search_twice(provider: SerpApiProvider) -> None:
        for query in ("one", "two"):
            with pytest.raises(SearchUnavailableError, match=message):
                await provider.search(query)

    server.run(search_twice)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"organic_results": []}),
        httpx.Response(200, json={"search_metadata": {"status": "Success"}, "organic_results": 1}),
        httpx.Response(302, headers={"location": "https://evil.com/"}),
        httpx.Response(400, json={"error": "Missing query"}),
    ],
)
def test_unexpected_reply_is_an_error_without_a_retry(answer: httpx.Response) -> None:
    server = Server(answer)

    with pytest.raises(SearchError):
        server.search()
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "problem",
    [
        httpx.ConnectError(f"cannot connect to https://serpapi.com/?api_key={KEY}"),
        httpx.Response(401, json={"error": f"Invalid API key {KEY}"}),
        httpx.Response(500, text=KEY),
        httpx.Response(400, text=KEY),
        httpx.Response(200, text=KEY),
    ],
)
def test_key_is_in_no_error_and_no_log(problem: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")  # Not muted by ``configure_logging``.
    with pytest.raises(SearchError) as caught:
        Server(problem).search()

    assert KEY not in caplog.text + str(caught.value) + repr(caught.value)
    assert caught.value.__cause__ is None


def test_key_is_not_logged_by_the_http_client(caplog: pytest.LogCaptureFixture) -> None:
    async def another_request() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(200))
        async with httpx.AsyncClient(transport=transport) as http:
            await http.get("https://acme.com/other")

    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")
    assert Server(reply(result())).search()
    asyncio.run(another_request())

    assert KEY not in caplog.text
    assert "https://acme.com/other" in caplog.text  # Other requests are still logged.


# --- Turning it on and off ---------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "enabled"),
    [
        ({}, False),
        ({"serpapi_api_key": " "}, False),
        ({"serpapi_api_key": KEY, "max_searches_per_company": 0}, False),
        ({"serpapi_api_key": KEY}, True),
    ],
)
def test_search_is_off_without_a_key_or_a_budget(settings: dict[str, Any], enabled: bool) -> None:
    async def run() -> bool:
        async with open_search(Settings(**settings)) as search:
            return search is not None

    assert asyncio.run(run()) is enabled


# --- Normalised results ------------------------------------------------------


def test_results_become_records_with_clean_addresses() -> None:
    hits = [
        SearchHit("  About\n Acme ", "https://www.acme.com/about/?utm_source=google#team", "a  b"),
        SearchHit("Jane Doe - Acme", "https://in.linkedin.com/in/janedoe?trk=x", "CEO"),
        SearchHit("Acme | LinkedIn", "https://www.linkedin.com/company/acme", ""),
        SearchHit("News", "https://news.example.com/acme", ""),
        SearchHit("Not Acme", "https://acme.com.evil.com/about", ""),
    ]

    records = normalize_results(hits, "a query", "acme.com")

    assert [(str(r.url), r.source_type) for r in records] == [
        ("https://www.acme.com/about", SearchSource.COMPANY_WEBSITE),
        ("https://www.linkedin.com/in/janedoe", SearchSource.LINKEDIN_PROFILE),
        ("https://www.linkedin.com/company/acme", SearchSource.OTHER),
        ("https://news.example.com/acme", SearchSource.OTHER),
        ("https://acme.com.evil.com/about", SearchSource.OTHER),
    ]
    assert (records[0].title, records[0].snippet) == ("About Acme", "a b")
    assert {record.query for record in records} == {"a query"}


def test_repeated_and_unusable_addresses_are_dropped() -> None:
    urls = [
        "https://acme.com/team",
        "https://acme.com/team/",
        "https://acme.com/team?utm_source=x",
        "https://acme.com/report.pdf",
        "javascript:alert(1)",
        "not a url",
        "",
    ]

    records = normalize_results([SearchHit("T", url, "") for url in urls], "q", "acme.com")

    assert [str(record.url) for record in records] == ["https://acme.com/team"]


def test_long_texts_are_cut() -> None:
    [record] = normalize_results(
        [SearchHit("t" * 1000, "https://acme.com/", "s" * 9000)], "q", "acme.com"
    )

    assert (len(record.title), len(record.snippet)) == (200, 500)
