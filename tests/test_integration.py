"""Integration tests with a real browser. Not part of the normal test run.

``python -m pytest -m integration`` runs all of them. Add ``-k local`` for only
the one that needs no internet access.
"""

import asyncio
import threading
import time
from collections.abc import Iterator
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from app.browser import BrowserClient, Link
from app.config import Settings
from app.content_extractor import prepare_company
from app.crawler import crawl_and_process, crawl_domains, failed_document
from app.schemas import ProcessingStatus

pytestmark = pytest.mark.integration

TEXT = "Acme makes scheduling software that small clinics use every day. " * 3
# The links and the text only exist once the script has run.
SCRIPT_PAGE = """<html><head><title>Acme</title></head><body><img src="/logo.png"><script>
setTimeout(() => {
  document.body.insertAdjacentHTML("beforeend", "<p>%s</p>" +
    ["about", "team", "contact", "pricing", "product", "careers", "login"]
      .map(name => `<a href="/${name}">${name}</a>`).join(" "));
}, 200);
</script></body></html>""" % TEXT


HEADER = "<header>Acme home. Products. Pricing. Customers. Company. Sign in now.</header>"


def late_page(script: str, header: str = "") -> str:
    """Return a page whose text and link only exist once ``script`` has called ``show``."""
    return f"""<html><head><title>Acme</title></head><body>{header}<div id="root"></div><script>
    const show = () => document.getElementById("root").innerHTML =
      '<p>{TEXT}</p><a href="/team">Team</a>';
    {script}</script></body></html>"""


LATE_PAGES = {
    "/late/immediate": late_page("show();"),
    "/late/timer": late_page("setTimeout(show, 1500);"),
    "/late/network": late_page("fetch('/wait/1500').then(show);"),
    "/late/chain": late_page("fetch('/wait/200').then(() => setTimeout(show, 800));"),
    "/late/header": late_page("setTimeout(show, 1500);", HEADER),
    "/late/empty": late_page(""),
    "/late/only-header": late_page("", HEADER),
}


class LocalSite(BaseHTTPRequestHandler):
    """A small site with one page for each kind of problem."""

    requests: list[str] = []

    def do_GET(self) -> None:
        self.requests.append(self.path)
        plain = f"<html><head><title>Acme</title></head><body>{TEXT}</body></html>"
        if self.path == "/robots.txt":
            self._send(200, "User-agent: *\nDisallow: /careers", "text/plain")
        elif self.path == "/":
            self._send(200, SCRIPT_PAGE)
        elif self.path in LATE_PAGES:
            self._send(200, LATE_PAGES[self.path])
        elif self.path.startswith("/wait/"):
            time.sleep(int(self.path.removeprefix("/wait/")) / 1000)
            self._send(200, "{}")
        elif self.path.startswith("/people"):  # Page 1 has no number.
            number = int(self.path.partition("=")[2] or 1)
            next_page = f'<a rel="next" href="/people?page={number + 1}">More</a>'
            self._send(200, plain.replace("</body>", f"{next_page}</body>"))
        elif self.path == "/about":
            self._send(200, plain)
        elif self.path == "/team":  # Fails once.
            self._send(200 if self.requests.count("/team") > 1 else 503, plain)
        elif self.path == "/contact":
            self._send(403, plain)
        elif self.path == "/product":
            time.sleep(3)
            self._send(200, plain)
        else:
            self._send(404, plain)

    def _send(self, status: int, body: str, content_type: str = "text/html") -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body.encode())
        except OSError:
            pass  # The browser gave up waiting.

    def log_message(self, *_: Any) -> None:
        pass


@pytest.fixture
def local_site() -> Iterator[str]:
    LocalSite.requests.clear()
    with ThreadingHTTPServer(("127.0.0.1", 0), LocalSite) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


def test_local_site_with_every_kind_of_problem(local_site: str) -> None:
    settings = Settings(
        navigation_timeout_ms=1000, render_wait_ms=1000, crawl_delay_ms=0, max_page_attempts=2
    )

    [result] = asyncio.run(crawl_domains([local_site], settings))

    outcomes = {(page.url.path or "/").strip("/"): page.outcome.value for page in result.pages}
    assert outcomes == {
        "": "success",
        "about": "success",
        "team": "success",
        "contact": "blocked",
        "pricing": "http_error",
        "product": "timeout",
    }
    assert result.metadata().processing_status is ProcessingStatus.PARTIAL
    assert TEXT.strip() in result.pages[0].html
    assert {page.url.path: page.attempts for page in result.pages}["/team"] == 2
    assert not {"/login", "/careers", "/logo.png"} & set(LocalSite.requests)


def test_local_pages_with_late_content(local_site: str) -> None:
    async def run() -> dict[str, tuple[bool, int, str | None]]:
        settings = Settings(render_wait_ms=1000, render_retry_ms=3000, max_concurrent_pages=4)
        async with BrowserClient(settings) as browser:
            pages = await asyncio.gather(*(browser.load(local_site + p) for p in LATE_PAGES))
        return {
            path[6:]: (TEXT.strip() in page.text, len(page.links), page.rendering)
            for path, page in zip(LATE_PAGES, pages, strict=True)
        }

    assert asyncio.run(run()) == {
        "immediate": (True, 1, None),
        "timer": (True, 1, "late"),
        "network": (True, 1, "late"),
        "chain": (True, 1, "late"),
        "header": (True, 1, "late"),
        "empty": (False, 0, "missing"),
        "only-header": (False, 0, "missing"),
    }


def test_local_list_marks_its_next_page(local_site: str) -> None:
    async def run() -> tuple[Link, ...]:
        async with BrowserClient(Settings()) as browser:
            return (await browser.load(f"{local_site}/people?page=2")).links

    assert asyncio.run(run()) == (Link(f"{local_site}/people?page=3", "More", is_next=True),)


def test_local_crawl_survives_a_browser_crash(local_site: str) -> None:
    async def run() -> list[str]:
        async with BrowserClient(Settings()) as browser:
            first = await browser.load(f"{local_site}/about")
            assert browser._browser is not None
            await browser._browser.close()  # As if the process had ended.
            second = await browser.load(f"{local_site}/about")
            return [page.text for page in (first, second)]

    assert [TEXT.strip() in text for text in asyncio.run(run())] == [True, True]


@pytest.mark.parametrize("domain", ["postman.com", "supabase.com", "vapi.ai"])
def test_live_site(domain: str) -> None:
    """These may fail if a site is down, changes its layout or starts blocking."""
    settings = Settings(max_pages_per_domain=4)

    [result] = asyncio.run(crawl_domains([domain], settings))

    problems = [f"{page.url}: {page.error}" for page in result.pages if page.error]
    successful = result.metadata().successful_pages
    assert result.pages[0].outcome == "success", problems
    assert 3 <= len(successful) <= 4, problems
    assert all((url.host or "").endswith(domain) for url in successful)


@pytest.mark.parametrize("domain", ["postman.com", "supabase.com", "vapi.ai"])
def test_live_content(domain: str) -> None:
    settings = Settings(max_pages_per_domain=4)
    prepare = partial(prepare_company, settings=settings)

    [document] = asyncio.run(
        crawl_and_process([domain], settings, prepare, failed_document)
    )

    assert domain.split(".")[0] in document.pages[0].text.lower()
    assert document.stats.estimated_tokens <= settings.max_company_tokens
    assert (document.stats.compression_ratio or 0) > 20
    assert all(page.quality != "failed" for page in document.pages)
    sources = {page.source_url for page in document.pages}
    assert sources <= set(document.crawl_metadata.successful_pages)
    text = "\n".join(page.text for page in document.pages).lower()
    assert "<script" not in text and "function(" not in text
