"""Tests for finding the people and user groups that a profile should contain."""

import time

import pytest
from builders import make_claims, make_company, make_page

from app.candidates import Candidates, find_candidates, find_people
from app.config import Settings
from app.pagetext import PageText, Source
from app.prompt import build_prompt, number_sources
from app.schemas import ExtractedFacts, PageDocument
from app.urls import brand_pattern
from app.validator import validate_claims

BRAND = brand_pattern("acme.com")
NOTHING = ExtractedFacts(
    company_overview=None, target_audience=[], contact_points=[], leadership=[]
)


def find(*texts: str | PageDocument) -> Candidates:
    pages = [
        text if isinstance(text, PageDocument) else make_page(text, f"https://acme.com/{number}")
        for number, text in enumerate(texts)
    ]
    return find_candidates(number_sources(make_company(*pages)), BRAND)


# --- People ------------------------------------------------------------------

CONTACT_PAGE = make_page(
    "# Contact us\n\n## Support\n\nOpen a ticket in the dashboard.\n\n## Privacy requests\n\n"
    "Where the law asks for a Grievance Officer or a similar contact, Jane Doe, General Counsel "
    "of Acme, Inc., serves in that role.",
    "https://acme.com/contact-us",
)


def test_general_counsel_on_a_contact_page_is_found_with_the_section() -> None:
    [person] = find("# Acme\n\nAcme is a calendar.", CONTACT_PAGE).people

    assert (person.name, person.role) == ("Jane Doe", "General Counsel")
    assert (person.source_id, person.heading) == ("S2", "Privacy requests")
    assert person.quote.endswith("Jane Doe, General Counsel of Acme, Inc., serves in that role.")


@pytest.mark.parametrize(
    ("text", "name", "role"),
    [
        ("## Leadership\n\n#### Jane Doe\n\nVP of Engineering", "Jane Doe", "VP of Engineering"),
        ("Our story began when Jane Doe, Acme's CEO, moved.", "Jane Doe", "CEO"),
        ("When Jane Doe, CEO of Acme, spoke, all listened.", "Jane Doe", "CEO"),
        ("Attn: Jane Doe, Head of Legal at Acme", "Jane Doe", "Head of Legal"),
        ("Mary Jane Doe is the chief executive of Acme.", "Mary Jane Doe", "chief executive"),
        ("## Our team\n\nJane van Doe\n\nProduct Architect", "Jane van Doe", "Product Architect"),
        ("## Our team\n\nJane Doe Product Architect", "Jane Doe", "Product Architect"),
        ("Acme's CTO Jane Doe wrote this guide.", "Jane Doe", "CTO"),
        ("Jane Doe, Deputy General Counsel of Acme", "Jane Doe", "Deputy General Counsel"),
    ],
)
def test_people_are_found_on_any_page_with_their_whole_title(
    text: str, name: str, role: str
) -> None:
    [person] = find(f"# Some page\n\n{text}").people

    assert person.name == name
    assert person.role.startswith(role)


@pytest.mark.parametrize(
    "text",
    [
        "“Acme saved us weeks.”\n\nJane Doe\n\nCEO",
        "Acme saved us weeks.\n\nJane Doe, CEO, Umbrella",
        "Jane Doe, CEO of Umbrella, uses Acme every day.",
        "Jane Doe, CTO of Acme customer Umbrella",
        "## Our investors\n\nJane Doe\n\nManaging Partner",
        "## Partners\n\n### The team\n\nJane Doe\n\nCEO",
        "Jane Doe is a former CEO of Acme.",
        "## Leadership\n\nMedia Contact\n\nPress Office",
        "Jane Doe joined the Acme webinar.",
    ],
)
def test_customers_investors_partners_and_others_are_no_candidates(text: str) -> None:
    assert find(f"# Acme\n\n{text}").people == ()


def test_people_on_customer_pages_are_no_candidates() -> None:
    page = make_page("# Umbrella\n\n## The team\n\nJane Doe\n\nCEO", "https://acme.com/customers/u")

    assert find(page).people == ()


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Acme is excited to welcome Jane Doe as its SVP of Engineering.", ["Jane Doe"]),
        ("Recently Jane Doe joined Acme as VP of Product.", ["Jane Doe"]),
        ("Jane Doe - CEO and Co-Founder at Acme", ["Jane Doe"]),
        ("Acme CEO Jane Doe— on stage", ["Jane Doe"]),
        ("Introducing Jane Doe, Chief Technology Officer at Acme", ["Jane Doe"]),
        # Headlines, from which no name can be told for certain.
        ("Acme Appoints Jane Doe as Chief Technology Officer", []),
        ("Acme Appoints Industry Veteran Jane Doe Chief Technology Officer", []),
        ("Phoenix Appoints Founder and CEO of Acme, Robert F. Roe, to Its Board", []),
        ("Meet Jane Doe, Acme's New CFO and The Numbers Leader Betting Big", ["Jane Doe"]),
    ],
)
def test_only_the_name_is_taken_from_an_announcement(text: str, names: list[str]) -> None:
    assert [person.name for person in find(text).people] == names


def test_part_of_the_company_name_is_no_person() -> None:
    page = make_page("The CEO of Vista Equity Partners, Jane Doe, agrees.", "https://vista.com/")
    brand = brand_pattern("vistaequitypartners.com")

    people = find_people([PageText(Source("S1", page))], brand)

    assert [person.name for person in people] == ["Jane Doe"]


def test_person_on_several_pages_is_one_candidate() -> None:
    people = find(
        "Jane Doe, CEO of Acme", "## Leadership\n\nJane M. Doe\n\nCEO & Founder", CONTACT_PAGE
    ).people

    assert [(p.name, p.source_id) for p in people] == [("Jane Doe", "S1")]


def invented_word(number: int) -> str:
    return "A" + "".join(chr(ord("a") + int(digit)) for digit in str(number))


MANY_PAIRS = "\n\n".join(
    " ".join(invented_word(100 * n + k) for k in range(40))
    + " CEO; CTO; COO; CFO; VP; Director; Manager; Engineer; Counsel; President"
    for n in range(60)
)


@pytest.mark.parametrize(
    "text",
    [
        MANY_PAIRS,
        MANY_PAIRS.replace("\n\n", " "),
        "Aa Bb Cc Dd " * 5000 + "CEO",
        "Jane Doe, CEO of Umbrella. " * 2000,
        "\n\n".join(f"Jane{n} Doe{n}\n\nCEO" for n in range(2000)),
        "for developers and " * 5000,
        "VP of Engineering and Head of Sales, " * 2000,
        ("Jane Doe, the CTO, who " * 20 + "joined Acme as CTO. ") * 60,
    ],
)
def test_no_page_can_stall_the_search(text: str) -> None:
    started = time.perf_counter()

    assert find(text).people == ()

    assert time.perf_counter() - started < 10  # Takes less than one second.


# --- Groups ------------------------------------------------------------------

DEVELOPER_PAGES = [
    make_page("# Acme\n\nTalk to your calendar.", description="The calendar for developers."),
    make_page("# Platform\n\n## Built for developers, ready for work.", "https://acme.com/product"),
    make_page("# Quickstart\n\nDevelopers can use the API at once.", "https://docs.acme.com/start"),
    make_page("# Use cases\n\nAcme helps developers plan.", "https://acme.com/use-cases"),
]


def test_developers_are_found_across_different_kinds_of_pages() -> None:
    [group] = find(*DEVELOPER_PAGES).groups

    assert group.name == "developers"
    assert [(s.source_id, s.text) for s in group.statements] == [
        ("S1", "The calendar for developers."),
        ("S2", "Built for developers, ready for work."),
        ("S3", "Developers can use the API at once."),
        ("S4", "Acme helps developers plan."),
    ]


@pytest.mark.parametrize("kept", [(0,), (1, 2), (2, 3), (3, 1)])
def test_group_needs_the_definition_or_two_pages(kept: tuple[int, ...]) -> None:
    other = make_page("# Welcome", "https://acme.com/welcome")
    pages = [DEVELOPER_PAGES[number] for number in kept]

    assert [g.name for g in find(*([] if 0 in kept else [other]), *pages).groups] == ["developers"]


@pytest.mark.parametrize(
    "texts",
    [
        ["A workshop for students.", "# Welcome"],  # Only once, and not about the product.
        ["Plans for teams.", "Made for companies."],  # Too general.
        ["Get help from developers.", "A team of engineers answers."],  # Not whom it is for.
        ["We are hiring: a job for engineers.", "Join us. Our team is for engineers."],
        ["How Umbrella built a calendar for hospitals", "How Rally works for hospitals"],
        ["Healthcare is complicated.", "Banking runs on trust."],  # Would be a conclusion.
    ],
)
def test_groups_are_not_guessed(texts: list[str]) -> None:
    assert find(*texts).groups == ()


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("For individuals, teams, and enterprises", ["individuals", "enterprises"]),
        ("Developers, API and platform teams, and agencies use Acme", ["developers", "agencies"]),
        ("From start-ups to global enterprises, all plan here.", ["startups", "enterprises"]),
        ("Trusted by 500 clinics and hospitals", ["clinics", "hospitals"]),
    ],
)
def test_every_group_in_a_list_counts(text: str, names: list[str]) -> None:
    assert [group.name for group in find(text, f"In short: {text}").groups] == names


def test_same_sentence_on_every_page_counts_once() -> None:
    assert find("A workshop for students.", "A workshop for students.").groups == ()


# --- Coverage ----------------------------------------------------------------


def test_coverage_is_the_average_of_people_and_groups() -> None:
    document = make_company(CONTACT_PAGE, *DEVELOPER_PAGES)
    sources = number_sources(document)
    candidates = find_candidates(sources, BRAND)
    claim = {"source_id": "S3", "quote": "Built for developers", "segment": "Developers"}
    leader = {
        "source_id": "S1",
        "quote": "Jane Doe, General Counsel of Acme",
        "name": "Jane Doe",
        "role": "General Counsel",
        "linkedin_url": None,
    }
    empty = {"company_overview": [], "contact_points": [], "leadership": []}

    groups_only = validate_claims(make_claims(**empty, target_audience=[claim]), document, sources)

    assert candidates.coverage(NOTHING) == 0.0
    assert candidates.coverage(groups_only.facts) == 0.5
    assert [person.name for person in candidates.missing_people(groups_only.facts)] == ["Jane Doe"]
    assert candidates.missing_groups(groups_only.facts) == []
    both = make_claims(**empty | {"leadership": [leader]}, target_audience=[claim])
    assert candidates.coverage(validate_claims(both, document, sources).facts) == 1.0


def test_coverage_is_unknown_without_candidates() -> None:
    assert find("# Welcome").coverage(NOTHING) is None


# --- Prompt ------------------------------------------------------------------


def test_candidates_are_pointed_out_with_their_context() -> None:
    document = make_company(CONTACT_PAGE, *DEVELOPER_PAGES)

    prompt = build_prompt(document, number_sources(document), Settings())

    pointers = prompt.content.rpartition("</source>")[2]
    assert '- S1, under "Privacy requests": Where the law asks' in pointers
    assert "User groups that the sources name: developers (S2, S3, S4, S5)" in pointers
