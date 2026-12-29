"""Tests for deciding who works for a company.

The wrong candidates are modelled on real pages of the three target companies.
"""

import pytest
from builders import make_page

from app.leadership import NotConfirmed, find_statement, is_leading_role, is_person_name
from app.pagetext import PageText
from app.prompt import Source
from app.urls import brand_pattern

BRAND = brand_pattern("acme.com")


def find(name: str, role: str, text: str, url: str = "https://acme.com/", brand: str = BRAND):
    return find_statement(name, role, PageText(Source("S1", make_page(text, url))), brand)


@pytest.mark.parametrize(
    ("role", "text"),
    [
        ("CEO and co-founder", "It began when Jane Doe, Acme's CEO and co-founder, had an idea."),
        ("CEO", "Jane Doe is the CEO of Acme."),
        ("CEO", "Jane Doe, CEO, Acme"),
        ("CEO", "Jane Doe - CEO at Acme"),
        ("General Counsel", "In such cases Jane Doe, General Counsel of Acme, Inc., serves."),
        ("CEO", "Our Acme CEO Jane Doe founded the company."),
        ("CTO", "Jane Doe, CEO and CTO at Acme, agrees."),
        ("CEO", "Jane Doe (she/her) is CEO at Acme."),
        ("CEO", "The CEO of Acme, Jane Doe, agrees."),
        ("CEO", "Acme's CEO and co-founder Jane Doe agrees."),
    ],
)
def test_statement_that_ties_the_title_to_the_company_is_accepted(role: str, text: str) -> None:
    statement = find("Jane Doe", role, f"# News\n\nSomething else.\n\n{text}")

    assert statement.role == role
    assert "Jane Doe" in statement.quotes[0]


@pytest.mark.parametrize("role", ["CEO of Acme, Inc.", "Acme's CEO", "CEO, Acme", "CEO and"])
def test_company_name_is_not_part_of_the_role(role: str) -> None:
    assert find("Jane Doe", role, "Jane Doe, CEO of Acme, Inc., said so.").role == "CEO"


@pytest.mark.parametrize(
    ("claimed", "text", "stated"),
    [
        ("President", "Jane Doe, Vice President of Acme", "Vice President"),
        ("CEO", "Jane Doe is the interim CEO of Acme.", "interim CEO"),
        ("Founder", "Jane Doe, Co-Founder of Acme", "Co-Founder"),
        ("General Counsel", "Jane Doe, Deputy General Counsel at Acme", "Deputy General Counsel"),
        ("VP", "Jane Doe, VP of Engineering at Acme", "VP of Engineering"),
        ("Head of Sales", "Jane Doe, Head of Sales Operations, Acme", "Head of Sales Operations"),
        ("Director", "## Our team\n\nJane Doe\n\nAssistant Director", "Assistant Director"),
    ],
)
def test_shortened_title_is_replaced_by_the_whole_one(
    claimed: str, text: str, stated: str
) -> None:
    assert find("Jane Doe", claimed, text).role == stated


@pytest.mark.parametrize("claimed", ["CEO", "Chief Counsel", "General Counsel and CEO"])
def test_title_that_is_not_stated_is_rejected(claimed: str) -> None:
    text = "Jane Doe, General Counsel of Acme. She is the assistant to the CEO of Acme."

    with pytest.raises(NotConfirmed):
        find("Jane Doe", claimed, text)


@pytest.mark.parametrize(
    "heading",
    [
        "Leadership",
        "The founders",
        "Our team",
        "Meet the team",
        "Executive Team",
        "Meet our leaders",
        "Leadership team at Acme",
    ],
)
def test_name_card_under_a_team_heading_is_accepted(heading: str) -> None:
    statement = find("Jane Doe", "CTO", f"# About\n\n## {heading}\n\n#### Jane Doe\n\nCTO")

    assert statement.quotes == ["Jane Doe CTO"]


def test_name_card_with_a_biography_is_accepted() -> None:
    text = (
        "# Press\n\n## Media assets\n\n#### Jane Doe\n\nCTO/Co-Founder\n\n"
        "Jane grew up in Pune. She started Acme as a side project in 2014."
    )

    statement = find("Jane Doe", "CTO/Co-Founder", text)

    assert statement.quotes == [
        "Jane Doe CTO/Co-Founder",
        "She started Acme as a side project in 2014.",
    ]


@pytest.mark.parametrize(
    ("role", "text", "reason"),
    [
        ("CTO", "Jane Doe, CTO, Phoenix Energy", "another organisation"),
        ("CTO", "## Leadership\n\nJane Doe, CTO at Phoenix Energy", "another organisation"),
        ("Founder", "## Individual investors\n\nJane Doe\n\nPhoenix Founder", "someone else"),
        ("Founder", "## Our investors\n\nJane Doe\n\nFounder", "investors"),
        ("CEO", "## Our team\n\n### What customers say\n\nJane Doe\n\nCEO", "customers"),
        ("CEO", "# Home\n\n“It just works with Acme.”\n\nJane Doe\n\nCEO", "testimonial"),
        ("CEO", "# Home\n\nJane Doe\n\nCEO", "nothing says"),
        ("CEO", "Jane Doe, the CEO, loves Acme.", "nothing says"),
        ("CEO", "Jane Doe is a former CEO of Acme.", "former"),
        ("CEO", "Acme's CEO, John Roe, recruited Jane Doe.", "someone else"),
        ("CEO", "Jane Doe met John Roe, CEO of Acme.", "someone else"),
        ("CEO", "Jane Doe and the CEO of Acme agree.", "someone else"),
        ("CEO", "Jane Doe and her CEO at Acme agree.", "someone else"),
        ("CEO", "John Roe, CEO of Acme, and Jane Doe agree.", "someone else"),
        ("CEO", "Jane Doe joined Acme in 2014.", "not stated next to the name"),
        ("CEO", "John Roe is the CEO of Acme.", "does not mention"),
        ("CEO", "Jane Doe, CEO of Acme customer Phoenix", "another organisation"),
        ("CEO", "Jane Doe, CEO of Acme's partner Phoenix", "another organisation"),
        ("CEO", "Jane Doe, Acme customer and CEO", "nothing says"),
        ("Investor", "Jane Doe, Investor, Acme", "no job title"),
        ("Customer", "Jane Doe, Customer of Acme", "no job title"),
        ("", "Jane Doe of Acme", "no job title"),
    ],
)
def test_other_people_are_rejected(role: str, text: str, reason: str) -> None:
    with pytest.raises(NotConfirmed, match=reason):
        find("Jane Doe", role, text)


@pytest.mark.parametrize(
    "following",
    [
        "John Roe\n\nCEO\n\nHe founded Acme in 2014.",
        "John founded Acme in 2014.",
        "## History\n\nShe founded Acme in 2014.",
    ],
)
def test_biography_of_someone_else_proves_nothing(following: str) -> None:
    with pytest.raises(NotConfirmed, match="nothing says"):
        find("Jane Doe", "CTO", f"# Home\n\nJane Doe\n\nCTO\n\n{following}")


def test_customer_whose_biography_mentions_the_company_is_rejected() -> None:
    biography = "Jane leads the platform team at Phoenix, which uses Acme."
    text = f"# Home\n\n### Jane Doe\n\nCTO\n\n{biography}"

    with pytest.raises(NotConfirmed, match="nothing says"):
        find("Jane Doe", "CTO", text)


def test_team_card_on_a_customer_page_is_rejected() -> None:
    text = "# Rest\n\n## The team\n\nJane Doe\n\nCEO"

    with pytest.raises(NotConfirmed, match="customers"):
        find("Jane Doe", "CEO", text, url="https://acme.com/customers/rest")


def test_company_is_not_taken_for_a_person() -> None:
    with pytest.raises(NotConfirmed, match="not the name of a person"):
        find("Acme Labs", "CEO", "Acme Labs, CEO of Acme")


def test_a_common_word_is_not_taken_for_the_company() -> None:
    linear = brand_pattern("linear.app")

    assert find("Jane Doe", "CEO", "Jane Doe is the CEO of Linear.", brand=linear)
    with pytest.raises(NotConfirmed):
        find("Jane Doe", "Head", "Jane Doe, Head of linear algebra.", brand=linear)


@pytest.mark.parametrize(
    "name", ["Jane Doe", "Mary-Jane O'Neil", "Ludwig van Beethoven", "J. R. Smith", "山田太郎"]
)
def test_person_names(name: str) -> None:
    assert is_person_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "Jane",
        "the founders",
        "Todd & Rahul Fund",
        "jane@acme.com",
        "Team 42",
        "",
        "Vice President",
        "General Counsel",
        "Founder Jane",
    ],
)
def test_other_texts_are_not_person_names(name: str) -> None:
    assert not is_person_name(name)


# --- Announcements -----------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "text"),
    [
        ("SVP of Engineering", "Acme is excited to welcome Jane Doe as its SVP of Engineering."),
        ("Chief Financial Officer", "Acme welcomes Jane Doe as Chief Financial Officer."),
        ("VP of Product", "A few months ago, Jane Doe joined Acme as VP of Product."),
        ("SVP of Engineering", "Meet Jane Doe, Acme’s New SVP of Engineering"),
        ("CTO", "We are happy to say that Jane Doe has joined Acme as our new CTO (Technology)."),
        ("CTO", "Jane Doe, formerly CEO of Phoenix, joins the Acme leadership team as CTO."),
        ("CTO", "Acme, the voice platform, today announced the appointment of Jane Doe as CTO."),
        ("CTO", "Acme, a tool for sales, support, and marketing, has named Jane Doe CTO."),
        ("CTO", "Acme has promoted Jane Doe (https://www.linkedin.com/in/jane) to CTO."),
        ("CTO", "Acme named enterprise SaaS veteran Jane Doe CTO."),
        ("CTO", "Acme announced Jane Doe as the company’s next CTO."),
        ("CTO", "Acme today announced Jane Doe has joined its product team as the CTO."),
        ("CTO", "We are thrilled that Jane Doe has joined us as Acme’s first CTO."),
    ],
)
def test_announcement_that_names_the_company_as_employer_is_accepted(role: str, text: str) -> None:
    statement = find("Jane Doe", role, f"# News\n\nSomething else.\n\n{text}")

    assert statement.role == role
    assert statement.quotes == [text]


@pytest.mark.parametrize(
    "text",
    [
        # Another employer.
        "Phoenix is excited to welcome Jane Doe as its CTO.",
        "Acme helped Phoenix welcome Jane Doe as its CTO.",
        "Acme customer Phoenix welcomed Jane Doe as its CTO.",
        "Acme’s partner Phoenix named Jane Doe CTO.",
        "An investor in Acme named Jane Doe as CTO.",
        "Phoenix, a partner of Acme, today announced the appointment of Jane Doe as CTO.",
        "Phoenix, an Acme portfolio company, appoints Jane Doe as CTO.",
        "Acme welcomed Jane Doe as CTO of Phoenix.",
        "Acme welcomed Jane Doe, CTO of Phoenix, as its guest.",
        "Jane Doe joined Phoenix as CTO after a demo of Acme.",
        "Jane Doe joined Acme customer Phoenix as CTO.",
        "Acme today announced that Jane Doe has joined its customer team Phoenix as CTO.",
        # The employer is not named.
        "We are excited to welcome Jane Doe as our CTO.",
        "Jane Doe has joined the team as our new CTO.",
        # Another person's title.
        "Acme named John Roe successor to Jane Doe as CTO.",
        "Acme welcomed John Roe and Jane Doe as CTO.",
        "Acme has hired someone succeeding Jane Doe as CTO.",
        "Acme welcomed Jane Doe as assistant to the CTO.",
        "John Roe and Jane Doe joined Acme as CEO and CTO.",
        "John Roe and engineer Jane Doe joined Acme as CEO and CTO.",
        "Acme welcomed feedback after hiring Jane Doe as CTO.",
        "Acme announced customer hires Jane Doe as CTO.",
        "Acme, the voice platform, and Phoenix, the bank, welcome Jane Doe as CTO.",
        "Jane Doe joined Acme as CTO John Roe left.",
        "Jane Doe joined Acme as the CTO search began.",
        # Another title.
        "Acme named Jane Doe CTO of the Year.",
        "Jane Doe joined Acme as CTO for Asia.",
        # No longer, not yet, or not at all.
        "Jane Doe joined Acme as CTO in 2019 and left in 2023.",
        "Jane Doe joined Acme as CTO and later became an advisor.",
        "It would help if Jane Doe joined Acme as CTO.",
        "Jane Doe has not joined Acme as CTO.",
        "Jane Doe will join Acme as CTO.",
        # The word, not the company.
        "To reach the acme, the acme named Jane Doe CTO.",
    ],
)
def test_similar_sentence_that_is_no_proof_is_rejected(text: str) -> None:
    with pytest.raises(NotConfirmed):
        find("Jane Doe", "CTO", f"# News\n\nSomething else.\n\n{text}")


def test_task_is_not_taken_for_a_title() -> None:
    with pytest.raises(NotConfirmed):
        find("Jane Doe", "Partner", "Acme hired Jane Doe to partner with customers.")


def test_byline_does_not_name_the_company() -> None:
    with pytest.raises(NotConfirmed):
        find("Jane Doe", "CEO", "# Our new product\n\nJane Doe CEO and Co-Founder\n\nToday, ...")


def test_announced_title_is_given_in_full() -> None:
    text = "Acme is excited to welcome Jane Doe as its interim Vice President of Sales."

    assert find("Jane Doe", "President", text).role == "interim Vice President of Sales"


def test_person_next_to_another_title_is_not_its_holder() -> None:
    text = "Meet Jane Doe, Acme's New CTO and The Mary Major Everyone Knows"

    assert find("Jane Doe", "CTO", text).role == "CTO"
    with pytest.raises(NotConfirmed):
        find("Mary Major", "CTO", text)


@pytest.mark.parametrize(
    "role",
    [
        "CEO & Co-Founder", "SVP of Engineering", "Head of Product", "General Counsel", "CISO",
        "Vice President of Sales", "Product Architect/Co-Founder", "Managing Director",
    ],
)  # fmt: skip
def test_leading_roles(role: str) -> None:
    assert is_leading_role(role)


@pytest.mark.parametrize(
    "role",
    ["Software Engineer", "Developer Advocate", "Recruiter", "Product Manager",
     "Executive Assistant to the CEO", "Associate Director", "Account Executive"],
)  # fmt: skip
def test_other_jobs_do_not_lead_the_company(role: str) -> None:
    assert not is_leading_role(role)


def test_symbols_are_no_part_of_a_name() -> None:
    assert is_person_name("Jane Doe")
    assert not is_person_name("REPLAY ↗ Jane Doe")
    assert not is_person_name("— Jane Doe")
