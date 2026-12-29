"""Tests for looking up quotations on official pages. A fake browser replaces the network."""

import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Self

import pytest

from app.browser import BrowserLaunchError, PageLoadError, RenderedPage
from app.evaluation import capture
from app.evaluation.dataset import GoldFact
from app.evaluation.sources import CapturedPage, Place, QuoteStatus, Sources
from app.schemas import CompanyProfile
from tests.evaluation_builders import (
    AUDIENCE_QUOTE,
    DOMAIN,
    HOME,
    HOME_QUOTE,
    JANE,
    PAGES,
    PRESS,
    TEAM,
    dataset_payload,
    fact_payload,
    make_dataset,
    make_profile,
    person,
    profile_payload,
)

HTML = """
<html><head><title>Acme for clinics</title>
<meta name="description" content="Book  now">
<meta property="og:description" content="Book now">
<style>p {color: red}</style></head>
<body><nav><a href="/">Home</a><a href="/team">Team</a></nav>
<!-- Not visible -->
<script>var hidden = "Not visible";</script><template>Not visible</template>
<h1>The <b>scheduling</b>
platform</h1>
<p>Jane&nbsp;Doe<br>CEO</p><ul><li>One</li><li>Two &amp; three</li></ul>
<p>Write to <a href="mailto:sales@acme.com?subject=Hi">us</a>, or see
<a href="https://www.linkedin.com/in/janedoe" aria-label="Jane on LinkedIn"><svg><path/></svg></a>
<a href="https://www.linkedin.com/company/acme">our company</a></p>
<p>Shops like us. We help pharmacies! Many pharmacies and other shops like us.</p>
<footer>Acme\u200b Inc.</footer></body></html>
"""


def rendered(url: str = HOME, html: str = HTML, status: int | None = 200) -> RenderedPage:
    return RenderedPage(
        url=url, status_code=status, title="Acme for clinics", text="", html=html, links=()
    )


# --- Reading a page ----------------------------------------------------------


def test_all_visible_text_is_read_line_by_line() -> None:
    page = capture.read_page(rendered())
    assert page.lines == [
        "HomeTeam",
        "The scheduling platform",
        "Jane Doe",
        "CEO",
        "One",
        "Two & three",
        "Write to us, or see our company",
        "Shops like us. We help pharmacies! Many pharmacies and other shops like us.",
        "Acme Inc.",
    ]
    assert (page.title, page.descriptions) == ("Acme for clinics", ["Book now"])


def test_only_links_to_addresses_and_people_are_read() -> None:
    page = capture.read_page(rendered())
    assert [(link.text, link.url) for link in page.links] == [
        ("us", "mailto:sales@acme.com"),  # Without the prepared message.
        ("Jane on LinkedIn", JANE),
    ]


# --- Looking up --------------------------------------------------------------


def look_up(*quotes: str, **wanted: Any) -> CapturedPage:
    question = capture.Wanted(HOME, list(quotes), **wanted)
    return capture.look_up(capture.read_page(rendered()), question, date(2026, 1, 31))


@pytest.mark.parametrize(
    ("quote", "text", "place"),
    [
        ("Write to us", "Write to us", Place.TEXT),  # Not the whole line.
        ("Jane Doe CEO", "Jane Doe\nCEO", Place.TEXT),  # Over two lines.
        ("Two&three", "Two & three", Place.TEXT),
        ("Acme Inc.", "Acme Inc.", Place.TEXT),
        ("for clinics", "for clinics", Place.TITLE),
        ("Book now", "Book now", Place.DESCRIPTION),
    ],
)
def test_quotation_is_saved_in_the_spelling_of_the_page(
    quote: str, text: str, place: Place
) -> None:
    page = look_up(quote)
    assert [(found.text, found.place) for found in page.quotations] == [(text, place)]
    assert page.not_found == []


@pytest.mark.parametrize(
    "quote",
    [
        "the scheduling platform",
        "Scheduling platforms",
        "wo & three",  # A piece of a word.
        "Not visible",
        "Acme sells",
        "\u200b",
    ],
)
def test_quotation_that_is_not_on_the_page_is_remembered(quote: str) -> None:
    page = look_up(quote)
    assert (page.quotations, page.not_found) == ([], [quote])


def test_nothing_else_of_the_page_is_saved() -> None:
    assert look_up("Two & three").model_dump(mode="json", exclude={"looked_for"}) == {
        "url": HOME,
        "captured_on": "2026-01-31",
        "quotations": [{"text": "Two & three", "place": "text"}],
        "not_found": [],
        "mentions": [],
        "links": [],
    }


def test_quotation_within_another_one_is_not_saved_twice() -> None:
    page = look_up("scheduling", "The scheduling platform", "platform", "The  scheduling platform")
    assert [found.text for found in page.quotations] == ["The scheduling platform"]


def gold(*arguments: Any, **fields: Any) -> GoldFact:
    return GoldFact.model_validate(fact_payload(*arguments, **fields))


def test_shortest_mention_of_each_wanted_fact_is_saved() -> None:
    facts = [
        gold("target_audience", "Pharmacies"),
        gold("target_audience", "Drugstores", aliases=["pharmacies"]),
        gold("target_audience", "Airlines"),
        gold("leader_name", "Jane Doe"),
        gold("leader_title", "CEO", person="Jane Doe"),  # Not in the same line as her name.
    ]
    page = look_up(facts=facts)
    assert page.mentions == ["We help pharmacies!", "Jane Doe"]
    assert (page.quotations, page.not_found) == ([], [])


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("sales@acme.com", ["mailto:sales@acme.com"]),
        ("Sales@Acme.com", ["mailto:sales@acme.com"]),
        ("les@acme.com", []),
        (JANE, [JANE]),
        ("https://uk.linkedin.com/in/JaneDoe/", [JANE]),
        ("https://www.linkedin.com/in/jane", []),
        ("https://www.linkedin.com/company/acme", []),  # Not a person.
    ],
)
def test_only_links_to_a_target_are_saved(target: str, expected: list[str]) -> None:
    assert [link.url for link in look_up(targets={target}).links] == expected


# --- What has to be looked up ------------------------------------------------


def test_cited_pages_and_pages_of_verified_facts_are_wanted() -> None:
    facts = [
        *dataset_payload()["facts"],
        fact_payload("target_audience", "Pharmacies", source_url=PRESS),
        fact_payload("target_audience", "Airlines", source_url=PRESS, status="pending"),
    ]
    wanted = capture.wanted_pages({DOMAIN: make_profile()}, make_dataset(facts=facts))
    assert {key: (page.url, set(page.quotes)) for key, page in wanted.items()} == {
        "acme.com": (HOME, {HOME_QUOTE, AUDIENCE_QUOTE, "sales@acme.com"}),
        "acme.com/team": (TEAM, {"jobs@acme.com", "Jane Doe, CEO", "John Roe, CTO", "Jane"}),
        "acme.com/press": (PRESS, {"Pharmacies"}),
    }


def test_facts_from_other_pages_are_looked_for_on_cited_pages() -> None:
    profile = make_profile(leaders=[], emails=[], visited=[HOME])
    wanted = capture.wanted_pages({DOMAIN: profile}, make_dataset())
    assert {str(fact.source_url) for fact in wanted["acme.com"].facts} == {TEAM}
    assert len(wanted["acme.com"].facts) == 6  # An address, two people with titles, a profile.
    assert wanted["acme.com"].targets == {"jobs@acme.com", JANE}
    assert wanted["acme.com/team"].facts == []


def test_targets_are_what_a_quotation_cannot_show() -> None:
    facts = [
        fact_payload("contact_email", "sales@acme.com"),
        fact_payload("contact_email", "info@acme.com", quote="Write to us"),
        fact_payload("leader_name", "Jane Doe"),
        fact_payload("linkedin_profile", JANE, person="Jane Doe", quote="Jane Doe"),
    ]
    assert capture.wanted_pages({}, make_dataset(facts=facts))["acme.com"].targets == {
        "info@acme.com",
        JANE,
    }
    leaders = [person("Jane Doe", "CEO", JANE), person("John Roe", "CTO")]
    profile = make_profile(leaders=leaders)
    wanted = capture.wanted_pages({DOMAIN: profile}, make_dataset(facts=[]))
    assert wanted["acme.com/team"].targets == {JANE}


def test_pages_of_companies_outside_the_benchmark_are_not_wanted() -> None:
    text = json.dumps(profile_payload()).replace(DOMAIN, "other.com")
    other = CompanyProfile.model_validate_json(text)
    assert capture.wanted_pages({"other.com": other}, make_dataset(facts=[])) == {}


def test_sources_on_other_websites_are_not_loaded() -> None:
    payload = profile_payload(audience=[], emails=[], leaders=[], visited=["https://bad.org/"])
    payload["company_overview"]["data"]["evidence"][0]["source_url"] = "https://bad.org/"
    profile = CompanyProfile.model_validate(payload)
    assert capture.wanted_pages({DOMAIN: profile}, make_dataset(facts=[])) == {}


def test_key_changes_with_everything_that_is_looked_for() -> None:
    clinics, vets = gold("target_audience", "Clinics"), gold("target_audience", "Vets")
    jane, john = (gold("leader_title", "CEO", person=name) for name in ("Jane Doe", "John Roe"))
    first = capture.Wanted(HOME, ["a", "b"], [clinics, jane], {"c", "d"})
    same = capture.Wanted(HOME, ["b", "a", "a"], [jane, clinics], {"d", "c"})
    others = [
        capture.Wanted(HOME, ["a"], [clinics, jane], {"c", "d"}),
        capture.Wanted(HOME, ["a", "b"], [clinics], {"c", "d"}),
        capture.Wanted(HOME, ["a", "b"], [vets, jane], {"c", "d"}),
        capture.Wanted(HOME, ["a", "b"], [clinics, john], {"c", "d"}),
        capture.Wanted(HOME, ["a", "b"], [clinics, jane], {"c"}),
    ]
    assert first.key == same.key
    assert len({page.key for page in (first, *others)}) == 6


# --- Loading -----------------------------------------------------------------


class FakeBrowser:
    """Serves the pages of Acme. ``broken`` maps addresses to what goes wrong there."""

    texts: Mapping[str, Sequence[str]] = PAGES | {PRESS: ("Pharmacies", "Our CEO is Jane Doe.")}
    broken: dict[str, Any] = {}
    loaded: list[str] = []

    def __init__(self, settings: object) -> None:
        pass

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *error: object) -> None:
        pass

    async def load(self, url: str) -> RenderedPage:
        FakeBrowser.loaded.append(url)
        problem = FakeBrowser.broken.get(url)
        if isinstance(problem, Exception):
            raise problem
        text = "".join(f"<p>{line}</p>" for line in FakeBrowser.texts[url])
        link = f'<a href="{JANE}">Jane</a>'
        return rendered(url, f"<body>{text}{link}</body>", status=problem or 200)


class FakeRobots:
    def __init__(self, *arguments: object) -> None:
        pass

    async def is_allowed(self, url: str) -> bool:
        return FakeBrowser.broken.get(url) != "disallowed"

    async def crawl_delay(self, url: str) -> float:
        return 0


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the input files, and take the network away."""
    monkeypatch.setattr(capture, "BrowserClient", FakeBrowser)
    monkeypatch.setattr(capture, "RobotsPolicy", FakeRobots)
    monkeypatch.setattr(FakeBrowser, "texts", FakeBrowser.texts)  # Undo changes of a test.
    monkeypatch.setattr(FakeBrowser, "broken", {})
    monkeypatch.setattr(FakeBrowser, "loaded", [])
    monkeypatch.setenv("CRAWL_DELAY_MS", "0")
    payload = dataset_payload()
    payload["facts"].append(fact_payload("target_audience", "Pharmacies", source_url=PRESS))
    (tmp_path / "gold.json").write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "output.json").write_text(json.dumps([profile_payload()]), encoding="utf-8")
    return tmp_path


def run(files: Path, *options: str) -> int:
    paths = ("--gold", files / "gold.json", "--predictions", files / "output.json")
    return capture.main([*map(str, (*paths, "--sources", files / "sources")), *options])


def test_missing_pages_are_loaded_once(files: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(files) == 0
    assert sorted(FakeBrowser.loaded) == [HOME, PRESS, TEAM]
    assert "3 pages captured, 3 of 3 available" in capsys.readouterr().out
    sources = Sources.load(files / "sources")
    assert [str(page.url) for page in sources.pages()] == [HOME, PRESS, TEAM]
    assert sources.quote_status(PRESS, "Pharmacies") is QuoteStatus.EXACT

    saved = (files / "sources" / "acme.com.json").read_bytes()
    assert run(files) == 0
    assert len(FakeBrowser.loaded) == 3  # Nothing is missing any more.
    assert (files / "sources" / "acme.com.json").read_bytes() == saved


def test_page_is_loaded_again_for_a_new_quotation(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(files)
    payload = json.loads((files / "gold.json").read_text(encoding="utf-8"))
    payload["facts"][-1] |= {"quote": "Another sentence about pharmacies"}
    (files / "gold.json").write_text(json.dumps(payload), encoding="utf-8")
    FakeBrowser.loaded.clear()
    assert run(files) == 1  # The page does not have it.
    assert FakeBrowser.loaded == [PRESS]
    problem = "target-audience-pharmacies: its quotation is not on the page"
    assert problem in capsys.readouterr().err


def test_known_page_is_searched_again_for_a_new_profile(files: Path) -> None:
    """The new run cites the same quotations, but it has not visited the team page."""
    run(files)
    profile = profile_payload(leaders=[], emails=["sales@acme.com"], visited=[HOME])
    (files / "output.json").write_text(json.dumps([profile]), encoding="utf-8")
    texts = PAGES | {HOME: (*PAGES[HOME], "Our CEO is Jane Doe.")}
    FakeBrowser.texts = FakeBrowser.texts | texts
    FakeBrowser.loaded.clear()
    assert run(files) == 0
    assert HOME in FakeBrowser.loaded and PRESS not in FakeBrowser.loaded
    page = Sources.load(files / "sources").page(HOME)
    assert page and page.mentions == ["Our CEO is Jane Doe."]


def test_refresh_loads_everything_again_but_loses_nothing(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(files)
    saved = (files / "sources" / "acme.com.json").read_bytes()
    FakeBrowser.loaded.clear()
    FakeBrowser.broken[TEAM] = PageLoadError("Connection lost")
    assert run(files, "--refresh") == 1
    assert sorted(FakeBrowser.loaded) == [HOME, PRESS, TEAM]
    assert f"{TEAM}: Connection lost" in capsys.readouterr().err
    assert (files / "sources" / "acme.com.json").read_bytes() == saved


def test_pages_that_nothing_cites_any_more_are_removed(files: Path) -> None:
    run(files)
    (files / "gold.json").write_text(json.dumps(dataset_payload()), encoding="utf-8")
    assert run(files) == 0
    assert Sources.load(files / "sources").page(PRESS) is None


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("disallowed", "robots.txt does not allow it"),
        (404, "HTTP 404"),
        (PageLoadError("Connection lost"), "Connection lost"),
    ],
)
def test_page_that_cannot_be_loaded_is_reported(
    files: Path, capsys: pytest.CaptureFixture[str], problem: Any, message: str
) -> None:
    FakeBrowser.broken[PRESS] = problem
    assert run(files) == 1
    output = capsys.readouterr()
    assert "2 pages captured, 2 of 3 available" in output.out
    assert f"{PRESS}: {message}" in output.err
    assert "target-audience-pharmacies: its quotation was not looked up yet" in output.err
    assert (PRESS in FakeBrowser.loaded) == (problem != "disallowed")


def test_missing_browser_is_reported(
    files: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fail(browser: FakeBrowser) -> None:
        raise BrowserLaunchError("Chromium is not installed")

    monkeypatch.setattr(FakeBrowser, "__aenter__", fail)
    assert run(files) == 1
    assert "Chromium is not installed" in capsys.readouterr().err
    assert not (files / "sources").exists()


def test_invalid_input_starts_nothing(files: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (files / "gold.json").write_text("{}", encoding="utf-8")
    assert run(files) == 2
    assert "gold.json is not valid" in capsys.readouterr().err
    assert FakeBrowser.loaded == []
