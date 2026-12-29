"""Tests for the search queries and for reading people from the results."""

import pytest

from app import leads
from app.schemas import SearchResult
from app.urls import brand_pattern

BRAND = brand_pattern("acme.com")
JANE = "https://www.linkedin.com/in/janedoe"


def linkedin(title: str, snippet: str = "", url: str = JANE) -> SearchResult:
    return SearchResult(
        title=title, url=url, snippet=snippet, source_type="linkedin_profile", query="q"
    )


def website(title: str, snippet: str = "", query: str = "q") -> SearchResult:
    return SearchResult(
        title=title,
        url="https://acme.com/blog/x",
        snippet=snippet,
        source_type="company_website",
        query=query,
    )


def test_queries_are_limited_to_the_company_or_linkedin() -> None:
    queries = [
        leads.leaders_on_website("acme.com"),
        leads.leaders_on_linkedin("acme.com"),
        leads.leaders_announced("acme.com"),
        leads.person_on_website("Jane Doe", "acme.com"),
        leads.person_on_linkedin("Jane Doe", "acme.com"),
    ]

    assert [query.split()[0] for query in queries] == [
        "site:acme.com",
        "site:linkedin.com/in",
        "site:acme.com",
        "site:acme.com",
        "site:linkedin.com/in",
    ]
    assert "founder" in queries[0] and "CEO" in queries[0]
    assert '"acme"' in queries[1] and '"acme"' in queries[4]


def test_name_cannot_change_the_query() -> None:
    query = leads.person_on_website('Jane" OR site:evil.com "Doe', "acme.com")

    assert query == 'site:acme.com "Jane OR site:evil.com Doe"'


@pytest.mark.parametrize(
    ("title", "snippet"),
    [
        ("Jane Doe - CEO - Acme | LinkedIn", ""),
        ("Jane Doe – Acme | LinkedIn", ""),
        ("Jane Doe, MBA - CEO at Acme | LinkedIn", ""),
        ("Jane Doe (She/Her) - Co-Founder @ Acme - LinkedIn", ""),
        ("Jane Doe - CEO - Acme Inc. | LinkedIn", ""),
        ("Jane Doe - Entrepreneur | LinkedIn", "Experience: Acme · Location: Berlin"),
        ("Jane Doe | LinkedIn", "Jane is the CEO of Acme, a scheduling platform."),
        ("Jane Doe - CEO @ acme.com. Go to ... | LinkedIn", ""),
    ],
)
def test_profile_of_a_leader_is_found(title: str, snippet: str) -> None:
    result = linkedin(title, snippet)

    assert leads.find_profile("Jane Doe", [result], BRAND) is result


@pytest.mark.parametrize(
    ("title", "snippet"),
    [
        ("Janet Doe - CEO - Acme | LinkedIn", ""),
        ("Mary Jane Doe - CEO - Acme | LinkedIn", ""),
        ("Jane Doe - CEO - Umbrella | LinkedIn", ""),
        ("Jane Doe - CEO - Umbrella | LinkedIn", "We compete with Acme and others."),
        ("Jane Doe - CEO - Acme Foods | LinkedIn", ""),
        ("Jane Doe - CEO - Acmetric | LinkedIn", ""),
        ("Jane Doe - Reached the acme of her career | LinkedIn", "at acme of things"),
        ("Jane Doe - Advisor, ex-Acme | LinkedIn", ""),
        ("Jane Doe - Consultant | LinkedIn", "Previously CTO at Acme"),
        ("Jane Doe - Head of IT at Acme customer Umbrella | LinkedIn", ""),
        ("Acme - Jane Doe | LinkedIn", ""),
        ("Jane D. - CEO - Acme | LinkedIn", ""),
        ("Jane Doe - CEO at acme | LinkedIn", ""),
    ],
)
def test_profile_with_any_doubt_is_not_used(title: str, snippet: str) -> None:
    assert leads.find_profile("Jane Doe", [linkedin(title, snippet)], BRAND) is None


def test_two_people_with_the_same_name_give_no_profile() -> None:
    jane = linkedin("Jane Doe - Acme | LinkedIn")
    namesake = linkedin(jane.title, url="https://www.linkedin.com/in/jane-doe-2")

    assert leads.find_profile("Jane Doe", [jane, jane], BRAND) is jane
    assert leads.find_profile("Jane Doe", [jane, namesake], BRAND) is None


def test_only_linkedin_profiles_count_as_profiles() -> None:
    assert leads.find_profile("Jane Doe", [website("Jane Doe - CEO - Acme")], BRAND) is None


def test_possible_leaders_are_people_with_a_title_at_the_company() -> None:
    results = [
        linkedin("Jane Doe - CEO - Acme | LinkedIn"),
        linkedin("Jane Doe - CEO - Acme | LinkedIn"),
        linkedin("John Roe - Acme | LinkedIn", "Co-founder at Acme"),
        linkedin("Jack Black - Acme | LinkedIn", "Software developer at Acme"),
        linkedin("Mia Wong - CTO - Umbrella | LinkedIn"),
        linkedin("Acme Team - CEO - Acme | LinkedIn"),
        linkedin("Paul P. - Founder, CEO @ Acme"),
        website("Ann Lee - CEO - Acme"),
    ]

    assert leads.possible_leaders(results, BRAND) == ["Jane Doe", "John Roe"]


@pytest.mark.parametrize(
    ("title", "snippet", "names"),
    [
        ("Meet Jane Doe, Acme’s New SVP of Engineering", "", ["Jane Doe"]),
        ("News", "Acme CEO and founder Jane Doe will be a guest.", ["Jane Doe"]),
        ("News", "Jane Doe. Founder & CEO @ Acme ; John Roe. CTO @ Acme", ["Jane Doe", "John Roe"]),
        # Google shows the texts of neighbouring elements without a space.
        ("Agenda", "Jane Doe, CEO, AcmeJohn Roe, CTO, Acme. 10:50", ["Jane Doe", "John Roe"]),
        ("Agenda", "Mia Wong, CEO, Umbrella · Jane Doe, CEO, Acme", ["Jane Doe"]),
        ("Agenda", "Mia Wong, CEO, Umbrella ... Paul Kim, CTO, Phoenix", []),
        ("Talk", "The CEO asks Ann Lee, Software Engineer at Acme.", []),
        ("Meet our founders", "", []),
        ("Meet Jane Doe", "Our new SVP of Engineering", []),
    ],
)
def test_leaders_named_in_a_result_are_recognised(
    title: str, snippet: str, names: list[str]
) -> None:
    page = leads.read_result(website(title, snippet), BRAND)

    assert page and list(page.leaders) == names


def test_founders_and_chief_officers_are_told_from_other_leaders() -> None:
    snippet = "Jane Doe, Co-Founder, Acme · John Roe, CTO, Acme · Ann Lee, VP of Product, Acme"

    page = leads.read_result(website("Agenda", snippet), BRAND)

    assert page and page.leaders == ("Jane Doe", "John Roe", "Ann Lee")
    assert page.top_leaders == ("Jane Doe", "John Roe")


@pytest.mark.parametrize(
    ("path", "title", "kind"),
    [
        ("about", "Our founders", "TEAM"),
        ("en/company/leadership", "Our founders", "TEAM"),
        ("blog/our-cto", "Meet our CTO", "ARTICLE"),
        ("library/7", "Meet our CTO", "OTHER"),
        ("events/scale-to-millions", "With our CTO", "EVENT"),
        ("acmecon-2026", "Our CEO", "EVENT"),
        ("blog/recap", "AcmeCon 2026: our CEO on stage", "EVENT"),
        ("blog/42", "Our founders speak at the voice summit", "EVENT"),
        ("blog/42", "An icon from 2026 for founders", "ARTICLE"),
    ],
)
def test_kind_of_a_page_is_read_from_its_address_and_title(
    path: str, title: str, kind: str
) -> None:
    result = website(title).model_copy(update={"url": f"https://acme.com/{path}"})

    page = leads.read_result(result, BRAND)

    assert page and page.kind.name == kind


@pytest.mark.parametrize(("title", "snippet"), [("News", "Release 2.0"), ("Pricing", "Jane Doe")])
def test_page_that_does_not_mention_leaders_is_not_worth_a_visit(title: str, snippet: str) -> None:
    assert leads.read_result(website(title, snippet), BRAND) is None


def test_page_with_the_person_searched_for_is_worth_a_visit() -> None:
    query = leads.person_on_website("Jane Doe", "acme.com")

    assert leads.read_result(website("News", "Hello from jane doe", query), BRAND)
    assert leads.read_result(website("News", "Release 2.0", query), BRAND) is None


@pytest.mark.parametrize(
    "url",
    [
        "https://acme.com/customers/phoenix",
        "https://acme.com/en/case-studies/phoenix",
        "https://acme.com/careers",
        "https://docs.acme.com/roles",
        "https://acme.com/blog/authors/jane_doe",  # "Jane Doe, CEO", but not of what.
    ],
)
def test_pages_that_cannot_prove_who_leads_the_company_are_left_out(url: str) -> None:
    result = website("Phoenix CEO Jane Doe on Acme").model_copy(update={"url": url})

    assert leads.read_result(result, BRAND) is None


def test_known_people_are_recognised_without_their_middle_name() -> None:
    names = ["Jane M. Doe", "John Roe"]

    assert list(leads.without_known(names, ["Jane Doe"])) == ["John Roe"]
