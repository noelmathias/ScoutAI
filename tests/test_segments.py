"""Tests for telling what kind of group a target segment is."""

import pytest

from app.schemas import SegmentKind
from app.segments import classify_segment, group_key, is_thing, only_describes, tidy_name

INDUSTRY, COMPANY_TYPE, ROLE = SegmentKind


@pytest.mark.parametrize(
    ("segment", "expected"),
    [
        ("Developers", ROLE),
        ("Beginner developers", ROLE),
        ("Vibe coders", ROLE),
        ("QA engineers", ROLE),
        ("API and platform teams", ROLE),
        ("Security and governance teams", ROLE),
        ("Sales teams", ROLE),
        ("Developer teams", ROLE),
        ("Marketing professionals", ROLE),
        ("Developers in banks", ROLE),
        ("Enterprise engineering teams", ROLE),  # Not "enterprises that engineer teams".
        ("Startup engineering teams", ROLE),
        ("Bank marketing teams", ROLE),
        ("Small business accounting teams", ROLE),
        ("Enterprise engineering leaders", ROLE),
        ("Developers testing APIs", ROLE),
        ("Startups recruiting engineers", COMPANY_TYPE),
        ("Enterprises managing engineering teams", COMPANY_TYPE),
        ("Banks marketing loans", INDUSTRY),
        ("Healthcare developers", ROLE),
        ("Startups", COMPANY_TYPE),
        ("Start-ups", COMPANY_TYPE),
        ("Enterprises", COMPANY_TYPE),
        ("Marketing agencies", COMPANY_TYPE),
        ("Startups and enterprises", COMPANY_TYPE),
        ("Small and medium businesses", COMPANY_TYPE),
        ("Large growing companies", COMPANY_TYPE),
        ("B2B SaaS companies", COMPANY_TYPE),
        ("Banks", INDUSTRY),
        ("Healthcare", INDUSTRY),
        ("Healthcare companies", INDUSTRY),
        ("Healthcare and retail companies", INDUSTRY),
        ("Financial services companies", INDUSTRY),
        ("Fintech startups", INDUSTRY),
        ("Hospitals and clinics", INDUSTRY),
    ],
)
def test_clear_names_get_a_kind(segment: str, expected: SegmentKind) -> None:
    assert classify_segment(segment, [f"Acme is made for {segment}."]) is expected


@pytest.mark.parametrize(
    "segment",
    [
        "Individuals",
        "Builders",
        "AI agents",
        "Teams",
        "Companies",
        "Early teams",
        "Enterprise teams",  # A type of company or a role?
        "Teams building and shipping APIs",
        "Teams in healthcare",
        "Enterprise planning teams",
        "Bank lending teams",
        "Enterprise engineering",
        "Enterprise and startup engineering teams",
        "Hackathon participants",
        "Startups and developers",
        "Developers, banks and startups",
        "Developer tools",
        "and",
        "",
    ],
)
def test_unclear_names_get_none(segment: str) -> None:
    assert classify_segment(segment, [f"Acme is made for {segment}."]) is None


def test_deciding_words_must_be_in_a_quotation() -> None:
    assert classify_segment("Healthcare companies", ["Made for companies."]) is None
    assert classify_segment("Healthcare companies", ["Made for healthcare."]) is INDUSTRY
    assert classify_segment("Developers", ["Loved by teams.", "For every developer."]) is ROLE
    assert classify_segment("Developers", []) is None


# --- The same group ----------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Startups", "Start-ups"),
        ("New startups", "Startups"),
        ("Enterprises", "Global enterprises"),
        ("Enterprises", "Enterprise customers"),
        ("Developers", "Developer teams"),
        ("Marketers", "Marketing teams"),
        ("Engineers", "Engineering teams"),
        ("Data analysts", "Data analytics teams"),
        ("Dental clinics", "Dental clinic teams"),
        ("Health companies", "Healthcare companies"),
        ("Banks", "Banking"),
        ("Manufacturers", "Manufacturing"),
        ("Small businesses", "Small business customers"),
        ("Accountants", "Accounting teams"),
        ("Leading startups", "Startups"),
        ("Security and governance teams", "Governance and security teams"),
    ],
)
def test_names_of_the_same_group_have_one_key(first: str, second: str) -> None:
    assert group_key(first) == group_key(second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Consumers", "Consultants"),
        ("Governments", "Governance teams"),
        ("Marketers", "Marketplaces"),
        ("Producers", "Product teams"),
        ("Software companies", "Software teams"),
        ("Financial companies", "Finance teams"),
        ("Data providers", "Data teams"),
        ("Marketing teams", "Marketing agencies"),
        ("Startups", "Early-stage startups"),
        ("Startups", "Fast-growing startups"),
        ("Companies", "Growing companies"),
        ("C developers", "C++ developers"),
        ("C++ developers", "C# developers"),
        ("Banks", "Bank customers"),
        ("Agencies", "Agency clients"),
        ("Accountants", "Account teams"),
        ("Contractors", "Contract teams"),
        ("Customers", "Custom teams"),
        ("Developers", "Developer companies"),
        ("Healthcare", "Healthcare providers"),
        ("Public companies", "Public organizations"),
        ("Startups", "Startup engineering teams"),
        ("Small businesses", "Large businesses"),
        ("Global companies", "Large companies"),
        ("Developers", "AI developers"),
        ("Builders", "Scaling teams"),
    ],
)
def test_different_groups_have_different_keys(first: str, second: str) -> None:
    assert group_key(first) != group_key(second)


@pytest.mark.parametrize(
    ("segment", "group", "expected"),
    [
        ("Developers who build APIs", "Developers", True),
        ("Developers building APIs", "Developers", True),
        ("Teams with many projects", "Teams", True),
        ("Developers in banks", "Developers", False),  # Of a certain industry.
        ("Developers at large enterprises", "Developers", False),
        ("Teams without developers", "Teams", False),
        ("Companies with 500 employees", "Companies", False),
        ("Healthcare developers", "Healthcare", False),
        ("Healthcare marketing teams", "Healthcare", False),
        ("Developers", "Developers", False),
    ],
)
def test_description_is_told_from_another_group(
    segment: str, group: str, expected: bool
) -> None:
    assert only_describes(segment, group) is expected


@pytest.mark.parametrize(
    ("segment", "expected"),
    [
        ("a new startup", "New startups"),
        ("every developer", "Developers"),
        ("an agency", "Agencies"),
        ("small business", "Small businesses"),
        ("SMB", "SMBs"),
        ("start-up", "Start-ups"),
        ("Developers", "Developers"),
        ("healthcare", "Healthcare"),
        ("A/B testers", "A/B testers"),
        ("developer experience", "Developer experience"),
        ("Developers at a startup", "Developers at a startup"),
        ("Teams building for an enterprise", "Teams building for an enterprise"),
        ("Startup and enterprise", "Startup and enterprise"),
        ("", ""),
    ],
)
def test_only_article_and_number_of_a_name_are_changed(segment: str, expected: str) -> None:
    assert tidy_name(segment) == expected


# --- Things ------------------------------------------------------------------


@pytest.mark.parametrize(
    "segment",
    [
        "API",
        "APIs",
        "public APIs",
        "SDKs and APIs",
        "APIs for developers",
        "Voice agents platform APIs",
        "Customer data",
        "Health data",
        "SQL databases",
        "Dashboards & reports",
        "Pricing plans",
        "Products",
        "Apps",
        "Tools",
        "Speed and reliability",
        "Rain",
        "rain and wind",
    ],
)
def test_clear_things_are_recognised(segment: str) -> None:
    assert is_thing(segment)


@pytest.mark.parametrize(
    "segment",
    [
        # Named after things
        "API teams",
        "API and platform teams",
        "App developers",
        "Data engineers",
        "Database administrators",
        "Email marketers",
        "Subscription businesses",
        "Payment processors",
        "Teams that work with customer data",
        "Teams building and shipping APIs",
        "Hobbyists building APIs",
        # Industries that sound like products
        "Payments",
        "Hardware",
        "Software",
        "Consumer products",
        "Consumer apps",
        "Building products",
        "Enterprise software",
        "Machine tools",
        "Industrial automation",
        "Wind and solar",
        # Departments
        "Product",
        "Data and analytics",
        # Others
        "Developers",
        "Banks",
        "Enterprises",
        "Healthcare providers",
        "Startup founders",
        "AI agents",
        "Libraries",
        "",
    ],
)
def test_possible_customers_are_not_taken_for_things(segment: str) -> None:
    assert not is_thing(segment)
