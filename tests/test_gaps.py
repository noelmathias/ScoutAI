"""Tests for measuring what is still missing."""

from typing import Any

import pytest
from builders import ABOUT_PAGE, make_page

from app import gaps
from app.gaps import Findings
from app.highlights import find_highlights
from app.schemas import InformationNeed, SearchResult

OVERVIEW, AUDIENCE, CONTACT, LEADERS, LINKEDIN = InformationNeed


def team(*names: str) -> str:
    return "# Leadership\n\n" + "\n\n".join(f"#### {name}\n\nCTO" for name in names)


def test_everything_is_missing_at_first_but_no_profile_without_a_leader() -> None:
    assert Findings("acme.com").missing([]) == [OVERVIEW, AUDIENCE, CONTACT, LEADERS]


def test_page_reports_what_it_added() -> None:
    findings = Findings("acme.com")

    news = findings.add(ABOUT_PAGE)

    assert news == [
        "company_overview",
        "target_audience: clinics",
        "contact_points: hello@acme.com",
        "leadership: Jane Doe, CEO & Co-Founder",
    ]
    # One group, one address and one leader are not enough to stop looking.
    assert findings.missing([]) == [AUDIENCE, CONTACT, LEADERS]
    assert findings.add(ABOUT_PAGE) == []


def test_nothing_is_missing_once_enough_is_known() -> None:
    findings = Findings("acme.com")
    names = ["Jane Doe", "John Roe", "Mia Wong"]
    urls = [f"https://www.linkedin.com/in/{name.split()[0].lower()}" for name in names]
    findings.add(ABOUT_PAGE)
    findings.add(
        make_page(
            f"{team(*names)}\n\nAcme is a calendar for schools, banks and hotels.",
            "https://acme.com/team",
            profiles=dict(zip(urls, names, strict=True)),
            emails={"sales@acme.com": "Sales", "press@acme.com": "Press"},
        )
    )

    assert list(findings.leaders) == names
    assert findings.missing([]) == []


def test_address_of_another_company_does_not_count() -> None:
    findings = Findings("acme.com")
    findings.add(make_page("Text", emails={"help@umbrella.com": "Umbrella"}))

    assert CONTACT in findings.missing([])


def test_profile_can_come_from_the_website_or_a_search() -> None:
    findings = Findings("acme.com")
    findings.add(make_page(team("Jane Doe", "John Roe")))
    assert findings.leaders_without_profile([]) == ["Jane Doe", "John Roe"]

    result = SearchResult(
        title="Jane Doe - CTO - Acme | LinkedIn",
        url="https://www.linkedin.com/in/janedoe",
        snippet="",
        source_type="linkedin_profile",
        query="q",
    )
    assert findings.leaders_without_profile([result]) == ["John Roe"]
    assert LINKEDIN in findings.missing([result])


def test_page_that_cannot_be_read_does_not_spoil_the_next_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_for_bad(pages: Any, brand: str) -> Any:
        if any("Bad" in text for page in pages for text in page.texts):
            raise RuntimeError("a bug")
        return find_highlights(pages, brand)

    monkeypatch.setattr(gaps, "find_highlights", fail_for_bad)
    findings = Findings("acme.com")

    with pytest.raises(RuntimeError):
        findings.add(make_page(f"Bad\n\n{team('John Roe')}"))
    assert findings.leaders == {}
    findings.add(ABOUT_PAGE)
    assert list(findings.leaders) == ["Jane Doe"]


def test_page_found_by_a_search_is_read_for_leaders_only() -> None:
    findings = Findings("acme.com")
    text = (
        "Acme is a scheduling platform for developers.\n\nWrite to press@acme.com.\n\n"
        "Jane Doe, CTO, Acme\n\nJohn Roe, CEO, Phoenix\n\nMia Wong, Software Engineer, Acme"
    )
    page = make_page(text, emails={"press@acme.com": "Press"}, found_by_search=True)

    assert findings.add(page) == ["leadership: Jane Doe, CTO"]
    assert findings.missing([]) == [OVERVIEW, AUDIENCE, CONTACT, LEADERS, LINKEDIN]


def test_profiles_of_founders_and_chief_officers_are_looked_for_first() -> None:
    findings = Findings("acme.com")
    titles = {"Ann Lee": "VP of Sales", "Jane Doe": "CFO", "Mia Wong": "Head of Product"}
    titles |= {"John Roe": "Founder & CEO"}
    findings.add(make_page("\n\n".join(f"{n}, {title} at Acme" for n, title in titles.items())))

    assert findings.leaders_without_profile([]) == ["Jane Doe", "John Roe", "Ann Lee", "Mia Wong"]
