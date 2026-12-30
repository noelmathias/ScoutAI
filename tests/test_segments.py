"""Tests for telling what kind of group a target segment is."""

import pytest

from app.schemas import SegmentKind
from app.segments import classify_segment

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
