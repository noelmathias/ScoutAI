"""Tests for the command-line entry point."""

import asyncio
import json
import logging
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from builders import ABOUT_PAGE, ABOUT_TEXT, answer, make_company, make_page

from app import crawler as crawler_module
from app import enricher as enricher_module
from app import main as main_module
from app.browser import BrowserLaunchError, RenderedPage
from app.config import Settings
from app.llm import OllamaClient
from app.main import main
from app.schemas import CompanyDocument, CompanyProfile, CrawlResult, PageResult


def test_valid_configuration_exits_cleanly() -> None:
    assert main() == 0


def test_invalid_configuration_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MAX_PAGES_PER_DOMAIN", "0")

    assert main() == 2
    assert "max_pages_per_domain" in capsys.readouterr().err.lower()


def crawl_result(outcome: str) -> CrawlResult:
    succeeded = outcome == "success"
    return CrawlResult(
        website_url="https://acme.com/",
        pages=[
            PageResult(
                url="https://acme.com/",
                outcome=outcome,
                attempts=1,
                title="Acme™",
                html="<html>" if succeeded else "",
                error=None if succeeded else "Timeout",
            )
        ],
    )


@pytest.mark.parametrize(("outcome", "exit_code"), [("success", 0), ("timeout", 1)])
def test_crawl_prints_a_json_summary_without_html(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    outcome: str,
    exit_code: int,
) -> None:
    async def fake_crawl(domains: list[str], _: Settings) -> list[CrawlResult]:
        assert domains == ["https://acme.com/"]
        return [crawl_result(outcome)]

    monkeypatch.setattr("app.main.crawl_domains", fake_crawl)

    assert main(["acme.com"]) == exit_code
    [summary] = json.loads(capsys.readouterr().out)
    assert summary["pages"][0]["outcome"] == outcome
    assert "html" not in summary["pages"][0]
    assert summary["crawl_metadata"]["pages_visited"] == ["https://acme.com/"]


def test_invalid_domain_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["not a domain"]) == 2
    assert "not a valid domain" in capsys.readouterr().err


def test_missing_browser_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(*_: object) -> None:
        raise BrowserLaunchError("not installed")

    monkeypatch.setattr("app.main.crawl_domains", fail)

    assert main(["acme.com"]) == 1


def test_content_option_prints_the_cleaned_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_crawl(
        domains: list[str], _: Settings, process: Any, on_failure: Any
    ) -> list[Any]:
        assert domains == ["https://acme.com/"]
        return [process(crawl_result("success"))]

    monkeypatch.setattr("app.main.crawl_and_process", fake_crawl)

    assert main(["--content", "acme.com"]) == 0
    [document] = json.loads(capsys.readouterr().out)
    assert document["pages"][0]["source_url"] == "https://acme.com/"
    assert document["stats"]["html_chars"] == len("<html>")
    assert "html" not in document["pages"][0]


# --- Enrichment --------------------------------------------------------------


@pytest.fixture
def output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(main_module, "OUTPUT_DIR", tmp_path / "output")
    return tmp_path / "output"


def use_fakes(
    monkeypatch: pytest.MonkeyPatch, chat: Any, documents: list[CompanyDocument]
) -> list[str]:
    """Replace the crawler and the Ollama server. Returns the list of events."""
    events: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        events.append(request.url.path)
        if isinstance(chat, Exception):
            raise chat
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["thinking"]})
        return httpx.Response(200, json={"message": {"content": json.dumps(chat)}})

    async def crawl(*_: object) -> list[CompanyDocument]:
        events.append("crawl")
        return documents

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(
        main_module, "OllamaClient", lambda settings: OllamaClient(settings, transport)
    )
    monkeypatch.setattr(main_module, "crawl_and_process", crawl)
    return events


def test_enrich_writes_profiles_and_metrics(
    monkeypatch: pytest.MonkeyPatch, output: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    events = use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE)])

    assert main(["--enrich", "acme.com"]) == 0

    assert events == ["/api/show", "crawl", "/api/chat"]
    [data] = json.loads((output / "output.json").read_text(encoding="utf-8"))
    mandatory = {"company_overview", "target_audience", "contact_points", "leadership"}
    assert mandatory | {"confidence_score", "crawl_metadata"} <= set(data)
    assert CompanyProfile.model_validate(data).confidence_score == 0.95
    assert data["leadership"]["data"][0]["evidence"][0]["quote"] == "Jane Doe CEO & Co-Founder"
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["totals"]["claims_supported"] == 5
    assert "confidence 0.95" in capsys.readouterr().out
    assert sorted(path.name for path in output.iterdir()) == ["metrics.json", "output.json"]


# --- Keeping results ---------------------------------------------------------

UNREACHABLE = make_company(url="https://bad.com/", failed_urls=("https://bad.com/",))


@pytest.fixture
def earlier(monkeypatch: pytest.MonkeyPatch, output: Path) -> dict[str, bytes]:
    """Write a good output, and return its files."""
    use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE)])
    assert main(["--enrich", "acme.com"]) == 0
    return files(output)


def files(output: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in output.iterdir()}


def statuses(output: Path, name: str) -> list[str]:
    return [profile["crawl_metadata"]["processing_status"] for profile in read(output, name)]


@pytest.mark.parametrize(
    ("documents", "expected"),
    [
        ([UNREACHABLE], ["failed"]),
        ([UNREACHABLE, make_company(ABOUT_PAGE)], ["failed", "completed"]),
    ],
)
def test_failed_company_never_replaces_the_earlier_output(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    earlier: dict[str, bytes],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    documents: list[CompanyDocument],
    expected: list[str],
) -> None:
    use_fakes(monkeypatch, answer(leadership=[]), documents)

    assert main(["--enrich", "bad.com", "acme.com"]) == 1

    written = files(output)
    assert {name: written.pop(name) for name in earlier} == earlier
    assert set(written) == {"partial.json", "partial_metrics.json"}
    assert statuses(output, "partial.json") == expected  # In the order of the command.
    assert len(read(output, "partial_metrics.json")["companies"]) == len(documents)
    assert "was not written or changed" in caplog.text
    assert "partial.json" in capsys.readouterr().out


def test_first_run_with_a_failure_writes_no_output(
    monkeypatch: pytest.MonkeyPatch, output: Path
) -> None:
    use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE), UNREACHABLE])

    assert main(["--enrich", "acme.com", "bad.com"]) == 1

    assert set(files(output)) == {"partial.json", "partial_metrics.json"}


def test_section_that_failed_makes_a_run_incomplete(
    monkeypatch: pytest.MonkeyPatch, output: Path, earlier: dict[str, bytes]
) -> None:
    invented = [{"source_id": "S1", "quote": "Made up words", "sentence": "Made up words."}] * 2
    use_fakes(monkeypatch, answer(company_overview=invented), [make_company(ABOUT_PAGE)])

    assert main(["--enrich", "acme.com"]) == 1

    assert files(output)["output.json"] == earlier["output.json"]
    assert statuses(output, "partial.json") == ["partial"]


@pytest.mark.parametrize("failure", ["timeout", "HTTP 500", "cut off", "malformed"])
def test_failed_second_request_keeps_the_earlier_output(
    monkeypatch: pytest.MonkeyPatch, output: Path, earlier: dict[str, bytes], failure: str
) -> None:
    replies = iter([answer(target_audience=[])])

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": []})
        if first := next(replies, None):
            return httpx.Response(200, json={"message": {"content": json.dumps(first)}})
        if failure == "timeout":
            raise httpx.ReadTimeout("no answer")
        if failure == "HTTP 500":
            return httpx.Response(500)
        reason = "length" if failure == "cut off" else "stop"
        reply = {"message": {"content": '{"company_overview": ['}, "done_reason": reason}
        return httpx.Response(200, json=reply)

    async def sleep(_: float) -> None:
        pass

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(main_module, "OllamaClient", lambda s: OllamaClient(s, transport))
    monkeypatch.setattr("app.llm.asyncio.sleep", sleep)

    assert main(["--enrich", "acme.com"]) == 1

    written = files(output)
    assert {name: written.pop(name) for name in earlier} == earlier
    assert set(written) == {"partial.json", "partial_metrics.json"}
    [profile] = read(output, "partial.json")
    assert profile["target_audience"]["status"] == "failed"
    assert profile["company_overview"]["status"] == "found"
    assert profile["crawl_metadata"]["processing_status"] == "partial"


@pytest.mark.parametrize("attempts", ["1", "2"])
@pytest.mark.parametrize("missing", [["company_overview"], ["target_audience"], "all"])
def test_empty_answer_keeps_the_earlier_output(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    earlier: dict[str, bytes],
    missing: list[str] | str,
    attempts: str,
) -> None:
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", attempts)
    empty = dict.fromkeys(answer() if missing == "all" else missing, [])
    use_fakes(monkeypatch, answer(**empty), [make_company(ABOUT_PAGE)])

    assert main(["--enrich", "acme.com"]) == 1

    written = files(output)
    assert {name: written.pop(name) for name in earlier} == earlier
    assert set(written) == {"partial.json", "partial_metrics.json"}


def test_run_with_only_a_further_group_missing_is_complete(
    monkeypatch: pytest.MonkeyPatch, output: Path, earlier: dict[str, bytes]
) -> None:
    more = make_page("# API\n\n## Built for developers, ready for work", "https://acme.com/api")
    docs = make_page("# Docs\n\nDevelopers can use the API at once.", "https://docs.acme.com/")
    events = use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE, more, docs)])

    assert main(["--enrich", "acme.com"]) == 0

    assert events.count("/api/chat") == 2  # The second request asked for "developers".
    assert files(output)["previous_output.json"] == earlier["output.json"]


def test_page_that_did_not_load_does_not_make_a_run_incomplete(
    monkeypatch: pytest.MonkeyPatch, output: Path
) -> None:
    document = make_company(ABOUT_PAGE, failed_urls=("https://acme.com/slow",))
    use_fakes(monkeypatch, answer(), [document])

    assert main(["--enrich", "acme.com"]) == 0

    assert statuses(output, "output.json") == ["partial"]


def test_complete_run_replaces_the_output_and_keeps_the_earlier_one(
    monkeypatch: pytest.MonkeyPatch, output: Path, earlier: dict[str, bytes]
) -> None:
    use_fakes(monkeypatch, answer(), [UNREACHABLE])
    assert main(["--enrich", "bad.com"]) == 1
    use_fakes(monkeypatch, answer(leadership=[]), [make_company(ABOUT_PAGE)])

    assert main(["--enrich", "acme.com"]) == 0

    written = files(output)
    assert set(written) == {"output.json", "metrics.json", "previous_output.json"}
    assert written["previous_output.json"] == earlier["output.json"]
    [profile] = read(output, "output.json")
    assert profile["leadership"]["status"] == "not_found"


@pytest.mark.parametrize(
    ("content", "is_kept"),
    [
        ('[{"website_url": "https://acme.com/", "new_field": 1}]', True),  # Another version's.
        ("not JSON", True),
        ("[]", False),
        ("only failed", False),
    ],
)
def test_earlier_output_is_only_dropped_if_it_has_nothing(
    monkeypatch: pytest.MonkeyPatch, output: Path, content: str, is_kept: bool
) -> None:
    use_fakes(monkeypatch, answer(), [UNREACHABLE])
    assert main(["--enrich", "bad.com"]) == 1
    if content == "only failed":
        content = (output / "partial.json").read_text(encoding="utf-8")
    (output / "output.json").write_text(content, encoding="utf-8")
    use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE)])

    assert main(["--enrich", "acme.com"]) == 0

    written = files(output)
    assert statuses(output, "output.json") == ["completed"]
    assert ("previous_output.json" in written) is is_kept
    assert not is_kept or written["previous_output.json"].decode() == content


def test_damaged_output_does_not_replace_a_complete_one_kept_before(
    monkeypatch: pytest.MonkeyPatch, output: Path, earlier: dict[str, bytes]
) -> None:
    assert main(["--enrich", "acme.com"]) == 0
    (output / "output.json").write_text("damaged", encoding="utf-8")

    assert main(["--enrich", "acme.com"]) == 0

    assert files(output)["previous_output.json"] == earlier["output.json"]


@pytest.mark.parametrize("has_previous", [False, True])
@pytest.mark.parametrize("locked", ["previous_output.json", "output.json", "metrics.json"])
def test_no_file_changes_if_one_cannot_be_replaced(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    earlier: dict[str, bytes],
    caplog: pytest.LogCaptureFixture,
    locked: str,
    has_previous: bool,
) -> None:
    if has_previous:
        use_fakes(monkeypatch, answer(leadership=[]), [make_company(ABOUT_PAGE)])
        assert main(["--enrich", "acme.com"]) == 0
    before = files(output)
    replace = Path.replace

    def fail_if_locked(self: Path, target: Path) -> Path:
        if target.name == locked:
            raise PermissionError("open in another program")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_if_locked)
    use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE, url="https://acme.org/")])

    assert main(["--enrich", "acme.com"]) == 1

    written = files(output)
    assert written.pop("partial.json")
    assert written == before
    assert "The profiles of 1 finished companies are in" in caplog.text


@pytest.mark.parametrize("broken", ["fsync", "replace"])
def test_files_are_written_completely_or_not_at_all(
    monkeypatch: pytest.MonkeyPatch, output: Path, earlier: dict[str, bytes], broken: str
) -> None:
    """The disk is full, or a file is locked, once the finished company has been saved."""
    use_fakes(monkeypatch, answer(leadership=[]), [make_company(ABOUT_PAGE)])
    calls = 0
    owner = main_module.os if broken == "fsync" else Path
    works = getattr(owner, broken)

    def fails_later(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls > 1:  # After partial.json.
            raise OSError("no")
        return works(*args)

    monkeypatch.setattr(owner, broken, fails_later)

    assert main(["--enrich", "acme.com"]) == 1

    written = files(output)
    assert {name: written[name] for name in earlier} == earlier
    assert set(written) - set(earlier) == {"partial.json"}


@pytest.mark.parametrize("has_earlier", [False, True])
def test_partial_file_of_an_earlier_run_is_not_taken_for_this_one(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    caplog: pytest.LogCaptureFixture,
    has_earlier: bool,
) -> None:
    use_fakes(monkeypatch, answer(), [UNREACHABLE])
    if has_earlier:
        assert main(["--enrich", "bad.com"]) == 1

    async def stop(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(main_module, "crawl_and_process", stop)

    assert main(["--enrich", "acme.com"]) == 130

    assert "Nothing of this run was saved" in caplog.text
    assert ("is from an earlier run" in caplog.text) is has_earlier
    assert (output / "partial.json").exists() is has_earlier


def test_interrupted_run_keeps_what_was_finished(
    monkeypatch: pytest.MonkeyPatch,
    output: Path,
    earlier: dict[str, bytes],
    caplog: pytest.LogCaptureFixture,
) -> None:
    (output / "partial_metrics.json").write_text("{}", encoding="utf-8")  # Of an earlier run.
    documents = [make_company(ABOUT_PAGE), make_company(ABOUT_PAGE, url="https://acme.org/")]
    use_fakes(monkeypatch, answer(), documents)
    enrich = enricher_module.enrich_company

    async def interrupted(document: CompanyDocument, *others: Any) -> Any:
        if document is documents[1]:
            await asyncio.sleep(0.2)
            raise KeyboardInterrupt
        return await enrich(document, *others)

    monkeypatch.setattr(enricher_module, "enrich_company", interrupted)

    assert main(["--enrich", "acme.com", "acme.org"]) == 130

    [finished] = [CompanyProfile.model_validate(item) for item in read(output, "partial.json")]
    assert str(finished.website_url) == "https://acme.com/"
    written = files(output)
    assert set(written) == {*earlier, "partial.json"}
    assert {name: written[name] for name in earlier} == earlier
    assert "1 companies were finished" in caplog.text


def test_results_survive_if_the_output_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch, output: Path, caplog: pytest.LogCaptureFixture
) -> None:
    use_fakes(monkeypatch, answer(), [make_company(ABOUT_PAGE)])
    (output / "output.json").mkdir(parents=True)  # As if another program was in the way.

    assert main(["--enrich", "acme.com"]) == 1

    assert len(read(output, "partial.json")) == 1
    assert "could not be written" in caplog.text


class FakeBrowser:
    async def __aenter__(self) -> "FakeBrowser":
        return self

    async def __aexit__(self, *_: object) -> None:
        pass


class FakeCrawler:
    def __init__(self, homepage: str, *_: object) -> None:
        self.homepage = homepage

    async def run(self) -> CrawlResult:
        page = PageResult(url=self.homepage, outcome="success", attempts=1, html="<p>")
        return CrawlResult(website_url=self.homepage, pages=[page])


@pytest.fixture
def broken_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Crawl fake websites, and fail to prepare the content of bad.com."""

    def prepare(crawl: CrawlResult, settings: Settings) -> CompanyDocument:
        if crawl.website_url.host == "bad.com":
            raise RuntimeError("secret page content")
        return make_company(
            make_page(ABOUT_TEXT, str(crawl.website_url)), url=str(crawl.website_url)
        )

    use_fakes(monkeypatch, answer(contact_points=[], leadership=[]), [])
    monkeypatch.setattr(main_module, "crawl_and_process", crawler_module.crawl_and_process)
    monkeypatch.setattr(main_module, "prepare_company", prepare)
    monkeypatch.setattr(crawler_module, "BrowserClient", lambda _: FakeBrowser())
    monkeypatch.setattr(crawler_module, "DomainCrawler", FakeCrawler)


@pytest.mark.usefixtures("broken_preparation")
def test_company_whose_preparation_fails_is_written_as_failed(
    output: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    assert main(["--enrich", "acme.com", "bad.com", "acme.org"]) == 1

    text = (output / "partial.json").read_text(encoding="utf-8")
    first, bad, last = [CompanyProfile.model_validate(item) for item in json.loads(text)]
    for profile in (first, last):
        assert profile.crawl_metadata.processing_status == "completed"
        assert profile.company_overview.data and profile.confidence_score > 0
    assert str(bad.website_url) == "https://bad.com/"
    assert bad.crawl_metadata.processing_status == "failed"
    assert [str(url) for url in bad.crawl_metadata.pages_visited] == ["https://bad.com/"]
    assert bad.company_overview.error == "Content preparation failed; the log has the reason"
    assert bad.confidence_score == 0.0
    assert "secret" not in text + capsys.readouterr().err + caplog.text


@pytest.mark.usefixtures("broken_preparation")
def test_content_option_survives_a_failed_preparation(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--content", "acme.com", "bad.com", "acme.org"]) == 1

    documents = json.loads(capsys.readouterr().out)
    statuses = [document["crawl_metadata"]["processing_status"] for document in documents]
    assert statuses == ["completed", "failed", "completed"]
    assert [len(document["pages"]) for document in documents] == [1, 0, 1]


def test_unavailable_llm_is_noticed_before_crawling(
    monkeypatch: pytest.MonkeyPatch, output: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def no_pause(_: float) -> None:
        pass

    monkeypatch.setattr("app.llm.asyncio.sleep", no_pause)
    events = use_fakes(monkeypatch, httpx.ConnectError("refused"), [])

    assert main(["--enrich", "acme.com"]) == 1

    assert "crawl" not in events
    assert "ollama serve" in caplog.text
    assert not output.exists()


@pytest.mark.parametrize("arguments", [["--enrich"], ["--enrich", "not a domain"]])
def test_enrich_needs_valid_domains(arguments: list[str], output: Path) -> None:
    assert main(arguments) == 2
    assert not output.exists()


def test_server_credentials_are_not_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://user:s3cret@localhost:11434")

    with caplog.at_level("INFO"):
        main()

    assert "localhost:11434" in caplog.text
    assert "s3cret" not in caplog.text


# --- The whole pipeline with searches ----------------------------------------

KEY = "secret-key-1234567890"
JANE = "https://www.linkedin.com/in/janedoe"
COMPANIES = ["acme.com", "broken.com", "acme.org"]


class WebBrowser(FakeBrowser):
    """The companies' websites. Their leader is only named in a post that nothing links."""

    requests: list[str] = []

    def __init__(self, _: Settings) -> None:
        self.requests.clear()

    async def load(self, url: str) -> RenderedPage:
        self.requests.append(url)
        host = httpx.URL(url).host
        text = f"""<h1>About Acme</h1>
            <p>Acme is a scheduling platform for dental clinics.</p>
            <p>Acme helps clinics fill empty appointments.</p>
            <p>Write to hello@{host} for any question.</p>"""
        if url.endswith("/blog/start"):
            text = """<h1>Why we started</h1><p>Every dentist knows empty appointments.</p>
                <p>Jane Doe, CEO of Acme, tells how the company began in a small clinic.</p>"""
        html = f"<html><title>Acme</title><body><main>{text}</main></body></html>"
        return RenderedPage(url, 200, "Acme", text, html, ())


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Simulate the web, SerpApi and the LLM. Returns the search queries."""
    queries: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host != "serpapi.com":
            return httpx.Response(404)  # No robots.txt.
        assert request.url.params["api_key"] == KEY
        query = request.url.params["q"]
        queries.append(query)
        if "broken" in query:
            return httpx.Response(400, json={"error": f"key {KEY}"})
        results = []
        if query.startswith("site:acme.com (founder"):
            link = "https://acme.com/blog/start"
            results = [{"title": "Why we started", "link": link, "snippet": "By Acme CEO Jane Doe"}]
        elif query.startswith('site:linkedin.com/in "Jane Doe"'):
            results = [
                {"title": "Jane Doe - CEO - Acme | LinkedIn", "link": JANE},
                {"title": "Mia Wong - CTO - Acme | LinkedIn", "link": f"{JANE}2"},
            ]
        return httpx.Response(
            200, json={"search_metadata": {"status": "Success"}, "organic_results": results}
        )

    leaders = [
        {
            "source_id": "S1",
            "quote": f"{name}, {role} of Acme",
            "name": name,
            "role": role,
            "linkedin_url": None,
        }
        for name, role in (("Jane Doe", "CEO"), ("Mia Wong", "CTO"))
    ]
    use_fakes(monkeypatch, answer(leadership=leaders, contact_points=[]), [])
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    monkeypatch.setattr(main_module, "crawl_and_process", crawler_module.crawl_and_process)
    monkeypatch.setattr(crawler_module, "BrowserClient", WebBrowser)
    monkeypatch.setenv("CRAWL_DELAY_MS", "0")
    return queries


def read(output: Path, name: str) -> Any:
    return json.loads((output / name).read_text(encoding="utf-8"))


def test_search_leads_to_a_leader_and_its_failure_harms_nobody_else(
    monkeypatch: pytest.MonkeyPatch,
    web: list[str],
    output: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("SERPAPI_API_KEY", KEY)

    with caplog.at_level(logging.DEBUG):
        assert main(["--enrich", *COMPANIES]) == 0

    profiles = [CompanyProfile.model_validate(item) for item in read(output, "output.json")]
    acme, broken, other = profiles
    # Mia Wong is only named by a search result, so the claim is rejected.
    [leader] = acme.leadership.data
    assert (leader.name, leader.role, str(leader.linkedin_url)) == ("Jane Doe", "CEO", JANE)
    [written] = read(output, "output.json")[0]["leadership"]["data"]
    assert written["linkedin_url_source"] == "search_result"
    assert written["linkedin_verification_status"] == "externally_discovered_unverified"
    assert str(leader.evidence[0].source_url) == "https://acme.com/blog/start"
    for profile in (broken, other):
        assert profile.leadership.data == []
        assert profile.company_overview.data and profile.contact_points.data
        assert profile.crawl_metadata.processing_status == "completed"

    assert sum("broken" in query for query in web) == 1  # The other companies went on.
    assert sum("acme.org" in query for query in web) >= 1
    assert not any("linkedin.com" in url for url in WebBrowser.requests)
    metrics = read(output, "metrics.json")
    [profile] = metrics["companies"][0]["claims"]["linkedin_profiles"]
    assert (profile["name"], profile["origin"]) == ("Jane Doe", "search_result")
    assert profile["search_query"] == 'site:linkedin.com/in "Jane Doe" "acme"'
    assert metrics["totals"]["searches"] == len(web)
    tools = [action["tool"] for action in metrics["companies"][0]["navigation"]["actions"]]
    assert tools[:4] == ["visit_page", "search_google", "search_google", "visit_page"]

    written = "".join(path.read_text(encoding="utf-8") for path in output.iterdir())
    captured = capsys.readouterr()
    assert KEY not in written + captured.out + captured.err + caplog.text


def test_without_a_key_only_the_websites_are_used(web: list[str], output: Path) -> None:
    assert main(["--enrich", *COMPANIES]) == 0

    assert web == []
    assert WebBrowser.requests == [f"https://{domain}/" for domain in COMPANIES]
    for item in read(output, "output.json"):
        profile = CompanyProfile.model_validate(item)
        assert profile.company_overview.data and profile.contact_points.data
        assert profile.leadership.status == "not_found"
    assert read(output, "metrics.json")["external_api_cost_usd"] == 0


@pytest.mark.parametrize("mode", [[], ["--content"]])
def test_other_modes_show_what_the_crawler_did(
    monkeypatch: pytest.MonkeyPatch,
    web: list[str],
    capsys: pytest.CaptureFixture[str],
    mode: list[str],
) -> None:
    monkeypatch.setenv("SERPAPI_API_KEY", KEY)

    assert main([*mode, "acme.com"]) == 0

    out, err = capsys.readouterr()
    [item] = json.loads(out)
    assert item["navigation"]["stop_reason"] == "nothing_left"
    assert item["navigation"]["actions"][0]["target"] == "https://acme.com/"
    assert KEY not in out + err
