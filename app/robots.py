"""robots.txt rules, fetched once per host.

Uses Protego because the standard library's parser ignores wildcards and the
longest-match rule of RFC 9309, and so allows pages that sites disallow.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx
from protego import Protego

from app.utils import log_fields, retry_while

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RobotsRules:
    """The rules of one host. ``error`` is set if they could not be fetched."""

    parser: Protego
    error: str | None = None


class RobotsPolicy:
    """Answers whether, and how often, this crawler may load a page."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        bot_name: str,
        attempts: int,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._http = http
        self._bot_name = bot_name
        self._retrying = retry_while(lambda rules: rules.error is not None, attempts, sleep)
        self._rules: dict[str, RobotsRules] = {}

    async def rules_for(self, url: str) -> RobotsRules:
        """Return the rules of the URL's host, fetching them on first use."""
        robots_url = urljoin(url, "/robots.txt")
        if robots_url not in self._rules:
            rules = await self._retrying(self._fetch, robots_url)
            self._rules[robots_url] = rules
            logger.info(log_fields("robots_checked", url=robots_url, error=rules.error))
        return self._rules[robots_url]

    async def is_allowed(self, url: str) -> bool:
        """Tell whether the page may be loaded. Unknown rules mean no (RFC 9309)."""
        rules = await self.rules_for(url)
        return rules.error is None and rules.parser.can_fetch(url, self._bot_name)

    async def crawl_delay(self, url: str) -> float:
        """Return the delay the host asks for, in seconds, or 0."""
        rules = await self.rules_for(url)
        return float(rules.parser.crawl_delay(self._bot_name) or 0)

    async def _fetch(self, robots_url: str) -> RobotsRules:
        try:
            response = await self._http.get(robots_url)
        except (httpx.HTTPError, OSError) as exc:  # httpx lets some TLS errors through as they are.
            detail = f"{type(exc).__name__}: {exc}".rstrip(": ")
            return RobotsRules(Protego.parse(""), f"robots.txt could not be fetched ({detail})")
        if response.status_code >= 500 or response.status_code == 429:
            return RobotsRules(
                Protego.parse(""),
                f"robots.txt could not be fetched (HTTP {response.status_code})",
            )
        # Any other error status means there are no rules, so everything is allowed.
        return RobotsRules(Protego.parse(response.text if response.is_success else ""))
