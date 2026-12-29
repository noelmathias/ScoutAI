"""Google searches through SerpApi. Optional: without a key, nothing here is used.

``SearchProvider`` is all that the crawler needs, so another search service only takes
another class. A search result is a lead. It says which page may be worth a visit, but no
fact is ever taken from it.

The API key is part of the request's address, which SerpApi requires. Errors are therefore
reported by their kind only, and never with an address or the server's own words. The HTTP
client's own log line for such a request is dropped, however logging is set up.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field, SecretStr, TypeAdapter, ValidationError

from app.config import Settings
from app.schemas import LinkedInProfileUrl, SearchResult, SearchSource
from app.urls import is_in_scope, normalize_url
from app.utils import log_fields, retry_while

logger = logging.getLogger(__name__)
# httpx logs the address of every request.
logging.getLogger("httpx").addFilter(lambda record: "api_key=" not in record.getMessage())

SERPAPI_URL = "https://serpapi.com/search.json"
SEARCH_ATTEMPTS = 3
MAX_RESULTS = 10
MAX_TITLE_CHARS = 200
MAX_SNIPPET_CHARS = 500


class SearchError(Exception):
    """A search gave no usable answer. The message is safe to show to users."""


class SearchUnavailableError(SearchError):
    """No search can work in this run, for example because the key is wrong."""


class _TemporaryProblem(SearchError):
    """Trying again may help."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A result as the search service gives it."""

    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    async def search(self, query: str) -> list[SearchHit]:
        """Return the best results first.

        Raises:
            SearchError: If there is no usable answer.
        """
        ...


# --- SerpApi -----------------------------------------------------------------


class _Metadata(BaseModel):
    status: str


class _Response(BaseModel):
    """The parts used of a response. Results are checked one by one."""

    search_metadata: _Metadata
    organic_results: list[Any] = []


class _OrganicResult(BaseModel):
    title: str = Field(min_length=1)
    link: str = Field(min_length=1)
    snippet: str | None = None


class SerpApiProvider:
    """Searches Google with SerpApi. One instance is shared by all companies of a run."""

    def __init__(
        self,
        api_key: SecretStr,
        http: httpx.AsyncClient,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        url: str = SERPAPI_URL,
    ) -> None:
        self._api_key = api_key
        self._http = http
        self._url = url
        self._retrying = retry_while(
            lambda answer: isinstance(answer, _TemporaryProblem), SEARCH_ATTEMPTS, sleep
        )
        self._unavailable: str | None = None

    async def search(self, query: str) -> list[SearchHit]:
        if self._unavailable:  # Another company has already found out.
            raise SearchUnavailableError(self._unavailable)
        answer: list[SearchHit] | SearchError = await self._retrying(self._attempt, query)
        if isinstance(answer, SearchError):
            if isinstance(answer, SearchUnavailableError):
                self._unavailable = str(answer)
            raise answer
        return answer

    async def _attempt(self, query: str) -> list[SearchHit] | SearchError:
        """Send the request once. Problems are returned, so that some can be retried."""
        params = {
            "engine": "google",
            "q": query,
            "hl": "en",
            "api_key": self._api_key.get_secret_value(),
        }
        try:
            response = await self._http.get(self._url, params=params)
        except httpx.TimeoutException:
            return _TemporaryProblem("The search service did not answer in time")
        except httpx.HTTPError as exc:
            return _TemporaryProblem(f"The search service is not reachable ({type(exc).__name__})")
        match response.status_code:
            case 200:
                return _read_response(response.content)
            case 401 | 403:
                return SearchUnavailableError("The search service rejected SERPAPI_API_KEY")
            case 429:
                return SearchUnavailableError("The search quota or hourly limit is used up")
            case status if status >= 500:
                return _TemporaryProblem(f"The search service failed with HTTP {status}")
            case status:
                return SearchError(f"The search service refused the query with HTTP {status}")


def _read_response(content: bytes) -> list[SearchHit] | SearchError:
    try:
        response = _Response.model_validate_json(content)
    except ValidationError:
        return SearchError("The search service gave an unexpected reply")
    if response.search_metadata.status != "Success":
        return _TemporaryProblem("The search service could not complete the search")
    hits = []
    for item in response.organic_results[:MAX_RESULTS]:  # Empty if Google found nothing.
        try:
            result = _OrganicResult.model_validate(item)
        except ValidationError:
            continue  # One incomplete result does not make the others useless.
        hits.append(SearchHit(result.title, result.link, result.snippet or ""))
    return hits


@asynccontextmanager
async def open_search(settings: Settings) -> AsyncIterator[SearchProvider | None]:
    """Provide the configured search service, or ``None`` if searching is turned off."""
    if not settings.serpapi_api_key or not settings.max_searches_per_company:
        reason = "MAX_SEARCHES_PER_COMPANY is 0" if settings.serpapi_api_key else "no API key"
        logger.info(log_fields("search_disabled", reason=reason))
        yield None
        return
    # Redirects are not followed, because the address contains the key.
    async with httpx.AsyncClient(timeout=settings.search_timeout_seconds) as http:
        yield SerpApiProvider(settings.serpapi_api_key, http)


# --- Normalised results ------------------------------------------------------

_PROFILE_URL: TypeAdapter[Any] = TypeAdapter(LinkedInProfileUrl)


def normalize_results(hits: Sequence[SearchHit], query: str, domain: str) -> list[SearchResult]:
    """Turn results into records with clean addresses, each address once.

    Results whose address is not a web page, such as a PDF file, are dropped.
    """
    records: dict[str, SearchResult] = {}
    for hit in hits:
        try:
            url, source = str(_PROFILE_URL.validate_python(hit.url)), SearchSource.LINKEDIN_PROFILE
        except ValidationError:
            page = normalize_url(hit.url)
            if page is None:
                continue
            url = page
            on_website = is_in_scope(url, domain)
            source = SearchSource.COMPANY_WEBSITE if on_website else SearchSource.OTHER
        record = SearchResult(
            title=" ".join(hit.title.split())[:MAX_TITLE_CHARS],
            url=url,
            snippet=" ".join(hit.snippet.split())[:MAX_SNIPPET_CHARS],
            source_type=source,
            query=query,
        )
        records.setdefault(url, record)
    return list(records.values())
