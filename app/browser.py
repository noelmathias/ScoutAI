"""Browser lifecycle: launching Playwright and loading pages within limits.

This is the only module that uses Playwright. Others get a ``RenderedPage`` or a
``PageLoadError`` from here.
"""

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Self

from playwright.async_api import Browser, BrowserContext, Page, Playwright, Route
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

from app.config import Settings
from app.schemas import Rendering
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
# The length of the text outside of menus, footers and cookie banners. A page whose scripts
# are not finished often has those already.
_MEASURE_CONTENT = """() => {
    const length = e => (e.innerText ?? "").replace(/\\s+/g, " ").trim().length;
    const banner = ["cookie", "consent", "onetrust"]
        .flatMap(name => [`[id*=${name} i]`, `[class*=${name} i]`]);
    const chrome = ["nav", "header", "footer", "aside", "[role=navigation]", "[role=banner]",
        "[role=contentinfo]", "[role=dialog]", ...banner].join();
    if (!document.body) return 0;
    let total = length(document.body);
    for (const e of document.body.querySelectorAll(chrome)) {
        const isPart = e.parentElement.closest(chrome) || e.closest("main, article")
            || e.querySelector("main, article, h1");
        if (!isPart) total -= length(e);
    }
    return Math.max(total, 0);
}"""
_READ_LINKS = """anchors => anchors
    .filter(a => typeof a.href === "string")
    .map(a => [a.href, (a.textContent.trim() || a.ariaLabel || "").slice(0, 200),
        a.relList.contains("next")])"""


MAX_RESTARTS = 2  # Of a browser that has crashed, per run.
MIN_CONTENT_LENGTH = 50
CONTENT_CHECK_SECONDS = 0.25
CONTENT_CHECKS = 2  # So many times in a row, the text must not have grown.
MAX_SETTLE_SECONDS = 1.5  # For pages whose text keeps changing, such as animations.
SETTLED_GROWTH = 1.02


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
    is_next: bool = False  # Marked with rel="next".


@dataclass(frozen=True, slots=True)
class RenderedPage:
    """A page after its scripts have run. Any HTTP status is possible."""

    url: str
    status_code: int | None
    title: str
    text: str
    html: str
    links: tuple[Link, ...]
    rendering: Rendering | None = None  # Only set if the content was not there in time.
    retry_after: str | None = None  # The header of this name, if the server sent one.


class BrowserClient:
    """One headless Chromium, shared by all crawls.

    Use as an async context manager. At most ``max_concurrent_pages`` pages are
    open at any time, which bounds memory use. A browser that has crashed is started again.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._slots = asyncio.Semaphore(settings.max_concurrent_pages)
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._restarting = asyncio.Lock()
        self._restarts = 0

    async def __aenter__(self) -> Self:
        try:
            self._playwright = await async_playwright().start()
            await self._launch(self._playwright)
        except PlaywrightError as exc:
            await self._close()
            raise BrowserLaunchError(
                f"{_summary(exc)} If Chromium is not installed, run: "
                "python -m playwright install --only-shell chromium"
            ) from exc
        except BaseException:
            await self._close()
            raise
        return self

    async def _launch(self, playwright: Playwright) -> None:
        self._browser = await playwright.chromium.launch(headless=True)
        self._context = await self._browser.new_context(
            user_agent=USER_AGENT,
            locale="en-US",
            accept_downloads=False,
            service_workers="block",
        )
        self._context.set_default_navigation_timeout(self._settings.navigation_timeout_ms)
        self._context.set_default_timeout(self._settings.browser_timeout_ms)
        await self._context.route("**/*", _skip_heavy_resources)
        logger.info(log_fields("browser_started", version=self._browser.version))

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

        If the browser crashes meanwhile, it is started again and the page loaded once more.

        Raises:
            PageTimeoutError: If navigation or reading takes too long.
            PageLoadError: If the page cannot be loaded for any other reason.
        """
        used = self._browser
        try:
            return await self._load(url)
        except PageLoadError:
            if not await self._replace(used):
                raise
        return await self._load(url)

    async def _replace(self, used: Browser | None) -> bool:
        """Start the browser again if it has crashed, and tell whether there is a new one.

        Several pages notice the same crash, but only the first of them starts a browser.
        """
        async with self._restarting:
            if self._browser is not used:
                return True
            if used is None or self._playwright is None or used.is_connected():
                return False
            if self._restarts >= MAX_RESTARTS:
                logger.error(log_fields("browser_lost", restarts=self._restarts))
                return False
            self._restarts += 1
            logger.warning(log_fields("browser_crashed", restart=self._restarts))
            try:
                await self._launch(self._playwright)
            except PlaywrightError as exc:
                logger.error(log_fields("browser_restart_failed", error=_summary(exc)))
                return False
            return True

    async def _load(self, url: str) -> RenderedPage:
        if self._context is None:
            raise RuntimeError("BrowserClient must be used as an async context manager")
        async with self._slots:
            page: Page | None = None
            try:
                async with asyncio.timeout(self._settings.browser_timeout_ms / 1000):
                    page = await self._context.new_page()
                response = await page.goto(url, wait_until="domcontentloaded")
                status_code = response.status if response else None
                await self._wait_for_rendering(page)
                rendering = None
                if status_code is None or status_code < 400:
                    rendering = await self._wait_for_content(page)
                async with asyncio.timeout(self._settings.browser_timeout_ms / 1000):
                    rendered = await _read(page, status_code, rendering)
                retry_after = response.headers.get("retry-after") if response else None
                return replace(rendered, retry_after=retry_after)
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

    async def _wait_for_content(self, page: Page) -> Rendering | None:
        """Wait until the page has content that no longer grows.

        A quiet network does not mean that a script is done: it may use a timer, or wait for
        a slow answer. Most pages take two short checks. Only a page without any content gets
        ``render_retry_ms`` more, once, and without being requested again.
        """
        clock = asyncio.get_running_loop().time
        extra = self._settings.render_retry_ms / 1000
        give_up = clock() + extra
        settled_by = clock() + MAX_SETTLE_SECONDS
        async with asyncio.timeout(extra + self._settings.browser_timeout_ms / 1000):
            length = await _content_length(page)
            was_empty = length < MIN_CONTENT_LENGTH
            is_late = False
            unchanged = 0
            while True:
                if length < MIN_CONTENT_LENGTH:
                    if clock() >= give_up:
                        return Rendering.MISSING
                elif was_empty and not is_late:
                    is_late = True
                    settled_by = clock() + MAX_SETTLE_SECONDS
                elif unchanged >= CONTENT_CHECKS or clock() >= settled_by:
                    return Rendering.LATE if is_late else None
                await asyncio.sleep(CONTENT_CHECK_SECONDS)
                before, length = length, await _content_length(page)
                unchanged = unchanged + 1 if length <= before * SETTLED_GROWTH else 0

    async def _close(self) -> None:
        """Release everything that was started, even if one step fails."""
        for resource in (self._context, self._browser):
            if resource is not None:
                with suppress(PlaywrightError):
                    await resource.close()
        if self._playwright is not None:
            await self._playwright.stop()
        self._context = self._browser = self._playwright = None


async def _content_length(page: Page) -> int:
    try:
        return int(await page.evaluate(_MEASURE_CONTENT))
    except PlaywrightTimeoutError:
        raise
    except PlaywrightError:  # A script is leading to another page. Reading it comes later.
        return 0


async def _read(
    page: Page, status_code: int | None, rendering: Rendering | None = None
) -> RenderedPage:
    content = await page.evaluate(_READ_PAGE)
    links = await page.locator("a[href]").evaluate_all(_READ_LINKS)
    return RenderedPage(
        url=page.url,
        status_code=status_code,
        title=content["title"],
        text=content["text"],
        html=await page.content(),
        links=tuple(Link(*link) for link in links),
        rendering=rendering,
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
