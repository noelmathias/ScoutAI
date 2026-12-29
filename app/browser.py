"""Browser lifecycle: launching Playwright and loading pages within limits.

This is the only module that uses Playwright. Others get a ``RenderedPage`` or a
``PageLoadError`` from here.
"""

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from playwright.async_api import Browser, BrowserContext, Page, Playwright, Route
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

from app.config import Settings
from app.utils import log_fields

logger = logging.getLogger(__name__)

BOT_NAME = "CompanyInfoCrawler"
USER_AGENT = f"Mozilla/5.0 (compatible; {BOT_NAME}/1.0)"

# Not needed to read a page, and the largest part of its download and memory use.
_BLOCKED_RESOURCES = frozenset({"image", "media", "font"})

_READ_PAGE = """() => ({
    title: document.title,
    text: document.body?.innerText ?? "",
})"""
_READ_LINKS = """anchors => anchors
    .filter(a => typeof a.href === "string")
    .map(a => [a.href, (a.textContent.trim() || a.ariaLabel || "").slice(0, 200)])"""


class BrowserLaunchError(Exception):
    """The browser could not be started."""


class PageLoadError(Exception):
    """A page could not be loaded."""


class PageTimeoutError(PageLoadError):
    """A page did not load in time."""


@dataclass(frozen=True, slots=True)
class Link:
    """A link as it appears on a page."""

    url: str
    text: str


@dataclass(frozen=True, slots=True)
class RenderedPage:
    """A page after its scripts have run. Any HTTP status is possible."""

    url: str
    status_code: int | None
    title: str
    text: str
    html: str
    links: tuple[Link, ...]


class BrowserClient:
    """One headless Chromium, shared by all crawls.

    Use as an async context manager. At most ``max_concurrent_pages`` pages are
    open at any time, which bounds memory use.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._slots = asyncio.Semaphore(settings.max_concurrent_pages)
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None

    async def __aenter__(self) -> Self:
        try:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(headless=True)
            self._context = await self._browser.new_context(
                user_agent=USER_AGENT,
                locale="en-US",
                accept_downloads=False,
                service_workers="block",
            )
            self._context.set_default_navigation_timeout(self._settings.navigation_timeout_ms)
            self._context.set_default_timeout(self._settings.browser_timeout_ms)
            await self._context.route("**/*", _skip_heavy_resources)
        except PlaywrightError as exc:
            await self._close()
            raise BrowserLaunchError(
                f"{_summary(exc)} If Chromium is not installed, run: "
                "python -m playwright install --only-shell chromium"
            ) from exc
        except BaseException:
            await self._close()
            raise
        logger.info(log_fields("browser_started", version=self._browser.version))
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._close()
        logger.info(log_fields("browser_closed"))

    async def load(self, url: str) -> RenderedPage:
        """Open a URL in a new page, wait for it to render, and read it.

        Raises:
            PageTimeoutError: If navigation or reading takes too long.
            PageLoadError: If the page cannot be loaded for any other reason.
        """
        if self._context is None:
            raise RuntimeError("BrowserClient must be used as an async context manager")
        async with self._slots:
            page: Page | None = None
            try:
                async with asyncio.timeout(self._settings.browser_timeout_ms / 1000):
                    page = await self._context.new_page()
                response = await page.goto(url, wait_until="domcontentloaded")
                await self._wait_for_rendering(page)
                async with asyncio.timeout(self._settings.browser_timeout_ms / 1000):
                    return await _read(page, response.status if response else None)
            except (PlaywrightTimeoutError, TimeoutError) as exc:
                raise PageTimeoutError(_summary(exc) or "Reading the page timed out") from exc
            except PlaywrightError as exc:
                raise PageLoadError(_summary(exc)) from exc
            finally:
                if page is not None:
                    with suppress(PlaywrightError):
                        await page.close()

    async def _wait_for_rendering(self, page: Page) -> None:
        """Give scripts time to render. Pages that never go quiet are read as they are."""
        if self._settings.render_wait_ms:
            with suppress(PlaywrightTimeoutError):
                await page.wait_for_load_state(
                    "networkidle", timeout=self._settings.render_wait_ms
                )

    async def _close(self) -> None:
        """Release everything that was started, even if one step fails."""
        for resource in (self._context, self._browser):
            if resource is not None:
                with suppress(PlaywrightError):
                    await resource.close()
        if self._playwright is not None:
            await self._playwright.stop()
        self._context = self._browser = self._playwright = None


async def _read(page: Page, status_code: int | None) -> RenderedPage:
    content = await page.evaluate(_READ_PAGE)
    links = await page.locator("a[href]").evaluate_all(_READ_LINKS)
    return RenderedPage(
        url=page.url,
        status_code=status_code,
        title=content["title"],
        text=content["text"],
        html=await page.content(),
        links=tuple(Link(url, text) for url, text in links),
    )


async def _skip_heavy_resources(route: Route) -> None:
    # The page may close while a request is being handled.
    with suppress(PlaywrightError):
        if route.request.resource_type in _BLOCKED_RESOURCES:
            await route.abort()
        else:
            await route.continue_()


def _summary(exc: BaseException) -> str:
    """Return the first line of an error, without Playwright's call log."""
    return next(iter(str(exc).strip().splitlines()), "")
