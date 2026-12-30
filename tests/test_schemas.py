"""Tests for the extraction and output schemas."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from app.schemas import (
    CompanyOverview,
    CompanyProfile,
    ConfidenceBasis,
    ContactPoint,
    CrawlMetadata,
    Evidence,
    ExtractedClaims,
    ExtractedFacts,
    Section,
    TeamMember,
)

HOME = "https://acme.com/"
TEAM = "https://acme.com/team"
SECTIONS = ("company_overview", "target_audience", "contact_points", "leadership")


def evidence(url: str = HOME) -> list[dict[str, str]]:
    return [{"source_url": url, "quote": "Supporting text from the page."}]


def facts_payload() -> dict[str, Any]:
    """Return a valid LLM response."""
    return {
        "company_overview": {
            "summary": "Acme makes scheduling software. It serves small clinics.",
            "evidence": evidence(),
        },
        "target_audience": [{"segment": "Small clinics", "evidence": evidence()}],
        "contact_points": [{"email": "sales@acme.com", "evidence": evidence()}],
        "leadership": [
            {
                "name": "Jane Doe",
                "role": "CEO",
                "linkedin_url": "https://www.linkedin.com/in/janedoe",
                "evidence": evidence(TEAM),
            }
        ],
    }


def profile_payload() -> dict[str, Any]:
    """Return a valid, fully populated final profile."""
    return {
        "website_url": HOME,
        **{
            name: {"status": "found", "data": data}
            for name, data in facts_payload().items()
        },
        "confidence_score": 0.85,
        "confidence_basis": {"evidence_coverage": 1.0, "validation_pass_rate": 0.75},
        "crawl_metadata": {
            "processing_status": "completed",
            "pages_visited": [HOME, TEAM],
            "successful_pages": [HOME, TEAM],
        },
    }


def empty_section(name: str, status: str) -> dict[str, Any]:
    section: dict[str, Any] = {
        "status": status,
        "data": None if name == "company_overview" else [],
    }
    if status == "failed":
        section["error"] = "LLM request timed out"
    return section


# --- Valid output ------------------------------------------------------------


def test_full_profile_survives_a_json_round_trip() -> None:
    profile = CompanyProfile.model_validate(profile_payload())

    assert CompanyProfile.model_validate_json(profile.model_dump_json()) == profile


def test_output_json_is_exactly_the_documented_structure() -> None:
    profile = CompanyProfile.model_validate(profile_payload())

    dumped = json.loads(profile.model_dump_json())

    # Comparing text also checks the key order that readers see.
    assert json.dumps(dumped, indent=2) == json.dumps(profile_payload(), indent=2)


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CompanyProfile.model_validate({**profile_payload(), "phone": "123"})


def test_models_are_read_only() -> None:
    profile = CompanyProfile.model_validate(profile_payload())

    with pytest.raises(ValidationError, match="frozen"):
        profile.confidence_score = 1.0


# --- Missing information and failures ----------------------------------------


def test_nothing_published_is_a_completed_result() -> None:
    payload = profile_payload()
    for name in SECTIONS:
        payload[name] = empty_section(name, "not_found")

    dumped = json.loads(CompanyProfile.model_validate(payload).model_dump_json())

    assert dumped["contact_points"] == {"status": "not_found", "data": []}
    assert dumped["company_overview"] == {"status": "not_found", "data": None}
    assert dumped["crawl_metadata"]["processing_status"] == "completed"


def test_failed_section_keeps_its_reason_and_makes_the_result_partial() -> None:
    payload = profile_payload()
    payload["leadership"] = empty_section("leadership", "failed")
    payload["crawl_metadata"]["processing_status"] = "partial"

    dumped = json.loads(CompanyProfile.model_validate(payload).model_dump_json())

    assert dumped["leadership"] == {
        "status": "failed",
        "data": [],
        "error": "LLM request timed out",
    }


def test_unreachable_site_is_a_failed_result() -> None:
    payload = profile_payload()
    for name in SECTIONS:
        payload[name] = empty_section(name, "failed")
    payload["confidence_score"] = 0.0
    payload["confidence_basis"] = {"evidence_coverage": 0.0, "validation_pass_rate": 0.0}
    payload["crawl_metadata"] = {
        "processing_status": "failed",
        "pages_visited": [HOME],
        "successful_pages": [],
    }

    assert CompanyProfile.model_validate(payload).confidence_score == 0.0


@pytest.mark.parametrize("name", SECTIONS)
def test_information_cannot_be_called_unavailable_when_no_page_loaded(name: str) -> None:
    payload = profile_payload()
    for section in SECTIONS:
        payload[section] = empty_section(section, "failed")
    payload[name] = empty_section(name, "not_found")
    payload["crawl_metadata"].update(processing_status="partial", successful_pages=[])

    with pytest.raises(ValidationError, match="when no page was loaded"):
        CompanyProfile.model_validate(payload)


@pytest.mark.parametrize("name", SECTIONS)
def test_section_cannot_be_left_out(name: str) -> None:
    payload = profile_payload()
    del payload[name]

    with pytest.raises(ValidationError, match=rf"{name}\s+Field required"):
        CompanyProfile.model_validate(payload)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"status": "found", "data": []}, "data must be present"),
        ({"status": "not_found", "data": [{"email": "a@acme.com"}]}, "data must be present"),
        (
            {"status": "failed", "data": [{"email": "a@acme.com"}], "error": "Timeout"},
            "data must be present",
        ),
        ({"status": "failed", "data": []}, "error must be present"),
        ({"status": "not_found", "data": [], "error": "Timeout"}, "error must be present"),
        ({"status": "not_found"}, "Field required"),
        ({"status": "missing", "data": []}, "Input should be 'found'"),
    ],
)
def test_contradictory_section_is_rejected(section: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Section[list[ContactPoint]].model_validate(section)


def test_undiscoverable_team_details_are_null() -> None:
    dumped = TeamMember(name="Jane Doe").model_dump(mode="json")

    assert dumped == {"name": "Jane Doe", "role": None, "linkedin_url": None, "evidence": []}


JANE = "https://www.linkedin.com/in/janedoe"
ORIGINS = [
    ("company_website", "website_linked"),
    ("search_result", "externally_discovered_unverified"),
]


@pytest.mark.parametrize(("source", "status"), ORIGINS)
def test_origin_of_a_profile_is_written_and_read_again(source: str, status: str) -> None:
    fields = {
        "name": "Jane Doe",
        "role": "CEO",
        "linkedin_url": JANE,
        "linkedin_url_source": source,
        "linkedin_verification_status": status,
        "evidence": evidence(TEAM),
    }

    assert TeamMember.model_validate(fields).model_dump(mode="json") == fields


def test_older_profile_without_an_origin_stays_valid_and_unchanged() -> None:
    fields = {"name": "Jane Doe", "role": None, "linkedin_url": JANE, "evidence": []}

    assert TeamMember.model_validate(fields).model_dump(mode="json") == fields


@pytest.mark.parametrize(
    "fields",
    [
        {"linkedin_url_source": "search_result"},
        {"linkedin_verification_status": "website_linked"},
        {"linkedin_url": JANE, "linkedin_url_source": "search_result"},
        {"linkedin_url": JANE, "linkedin_verification_status": "website_linked"},
        *(
            {"linkedin_url": url, "linkedin_url_source": source, "linkedin_verification_status": s}
            for url, source, s in [
                (None, *ORIGINS[0]),
                (JANE, "search_result", "website_linked"),
                (JANE, "company_website", "externally_discovered_unverified"),
                (JANE, "search_result", "verified"),
            ]
        ),
    ],
)
def test_contradictory_origin_of_a_profile_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TeamMember(name="Jane Doe", **fields)


@pytest.mark.parametrize("value", ["", "   ", "N/A", "unknown", "Not found.", "None", "-"])
def test_placeholder_text_is_rejected(value: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        TeamMember(name="Jane Doe", role=value)

    assert exc_info.value.errors()[0]["loc"][0] == "role"


def test_domain_of_a_contact_is_only_written_if_it_is_not_the_companys() -> None:
    own = ContactPoint(email="info@acme.com").model_dump(mode="json")
    agency = ContactPoint(email="acme@agency.com", domain="third_party").model_dump(mode="json")

    assert own == {"email": "info@acme.com", "evidence": []}
    assert agency["domain"] == "third_party"


# --- LLM response ------------------------------------------------------------


def test_llm_response_may_report_nothing_found() -> None:
    facts = ExtractedFacts(
        company_overview=None, target_audience=[], contact_points=[], leadership=[]
    )

    assert facts.company_overview is None


@pytest.mark.parametrize("name", SECTIONS)
def test_llm_response_with_a_missing_key_is_malformed(name: str) -> None:
    payload = facts_payload()
    del payload[name]

    with pytest.raises(ValidationError, match=rf"{name}\s+Field required"):
        ExtractedFacts.model_validate(payload)


@pytest.mark.parametrize("field", ["confidence", "confidence_score", "confidence_basis"])
def test_llm_cannot_supply_confidence(field: str) -> None:
    ExtractedFacts.model_validate(facts_payload())  # Valid without the extra field.

    with pytest.raises(ValidationError, match=rf"{field}\s+Extra inputs"):
        ExtractedFacts.model_validate({**facts_payload(), field: 0.99})


def test_llm_is_never_asked_for_confidence_or_status() -> None:
    schema = json.dumps(ExtractedClaims.model_json_schema()).lower()

    assert "confidence" not in schema
    assert "status" not in schema


# --- Overview ----------------------------------------------------------------


@pytest.mark.parametrize(
    "summary",
    [
        "Acme makes software. It serves clinics.",
        "Acme Inc. makes software for U.S. clinics. It was founded by Dr. Doe.",
        "Acme uses Node.js and charges $9.50 a month. Is it popular? yes",
        "Acme sells to Widgets Inc. It is based in Paris.",
        "Acme supplies the U.S. Army. It is based in Ohio.",
        'Acme calls itself "the best." Clinics use it daily!',
    ],
)
def test_two_sentence_summary_is_accepted(summary: str) -> None:
    assert CompanyOverview(summary=summary).summary == summary


@pytest.mark.parametrize(
    "summary",
    [
        "Acme makes software.",
        "Acme makes software for clinics",
        "Acme makes software. It serves clinics. It is based in Paris.",
        "Acme makes software. " + "It serves clinics " * 40,
    ],
)
def test_other_summary_lengths_are_rejected(summary: str) -> None:
    with pytest.raises(ValidationError, match="exactly two sentences|at most 500"):
        CompanyOverview(summary=summary)


# --- URLs --------------------------------------------------------------------


@pytest.mark.parametrize(
    "url", ["", "acme.com", "/about", "https://", "ftp://acme.com", "javascript:alert(1)"]
)
def test_malformed_url_is_rejected(url: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        Evidence(source_url=url, quote="Supporting text.")
    assert exc_info.value.errors()[0]["loc"] == ("source_url",)

    with pytest.raises(ValidationError, match="website_url"):
        CompanyProfile.model_validate({**profile_payload(), "website_url": url})


@pytest.mark.parametrize(
    "url",
    [
        "https://www.linkedin.com/in/janedoe",
        "http://linkedin.com/in/janedoe/",
        "https://uk.linkedin.com/in/janedoe?trk=public_profile#about",
        "https://www.LinkedIn.com/in/janedoe/en",
    ],
)
def test_linkedin_profile_is_reduced_to_its_canonical_url(url: str) -> None:
    member = TeamMember(name="Jane Doe", linkedin_url=url)

    assert str(member.linkedin_url) == "https://www.linkedin.com/in/janedoe"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "janedoe",
        "linkedin.com/in/janedoe",
        "https://www.linkedin.com/",
        "https://www.linkedin.com/in/",
        "https://www.linkedin.com/company/acme",
        "https://notlinkedin.com/in/janedoe",
        "https://linkedin.com.evil.com/in/janedoe",
        "https://linkedin.com@evil.com/in/janedoe",
    ],
)
def test_other_urls_are_not_linkedin_profiles(url: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        TeamMember(name="Jane Doe", linkedin_url=url)

    assert exc_info.value.errors()[0]["loc"][0] == "linkedin_url"


# --- Emails ------------------------------------------------------------------


def test_valid_email_is_normalised() -> None:
    assert ContactPoint(email=" Sales@ACME.com ").email == "sales@acme.com"


@pytest.mark.parametrize(
    "email",
    [
        "",
        "sales",
        "sales@",
        "@acme.com",
        "sales@acme",
        "sales@@acme.com",
        "sales team@acme.com",
        "sales[at]acme.com",
        "mailto:sales@acme.com",
    ],
)
def test_invalid_email_is_rejected(email: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        ContactPoint(email=email)

    assert exc_info.value.errors()[0]["loc"] == ("email",)


# --- Confidence --------------------------------------------------------------


@pytest.mark.parametrize("score", [0, 0.0, 0.5, 1, 1.0])
def test_confidence_within_range_is_accepted(score: float) -> None:
    profile = CompanyProfile.model_validate({**profile_payload(), "confidence_score": score})

    assert profile.confidence_score == score


INVALID_SCORES = [-0.01, 1.01, 85, float("nan"), float("inf"), "0.9", True, None]


@pytest.mark.parametrize("score", INVALID_SCORES)
def test_invalid_confidence_score_is_rejected(score: Any) -> None:
    with pytest.raises(ValidationError) as exc_info:
        CompanyProfile.model_validate({**profile_payload(), "confidence_score": score})

    assert exc_info.value.errors()[0]["loc"] == ("confidence_score",)


@pytest.mark.parametrize("field", ["evidence_coverage", "validation_pass_rate"])
@pytest.mark.parametrize("score", INVALID_SCORES)
def test_invalid_confidence_basis_is_rejected(field: str, score: Any) -> None:
    basis = {"evidence_coverage": 1.0, "validation_pass_rate": 1.0, field: score}

    with pytest.raises(ValidationError) as exc_info:
        ConfidenceBasis.model_validate(basis)

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("field", ["confidence_score", "confidence_basis"])
def test_profile_cannot_be_created_unscored(field: str) -> None:
    payload = profile_payload()
    del payload[field]

    with pytest.raises(ValidationError, match=rf"{field}\s+Field required"):
        CompanyProfile.model_validate(payload)


# --- Crawl metadata ----------------------------------------------------------


@pytest.mark.parametrize(
    ("visited", "successful", "message"),
    [
        ([HOME], [HOME, TEAM], "must all appear in pages_visited"),
        ([HOME, HOME], [HOME], "listed twice"),
        ([HOME, TEAM], [HOME, HOME], "listed twice"),
    ],
)
def test_inconsistent_page_lists_are_rejected(
    visited: list[str], successful: list[str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        CrawlMetadata(
            processing_status="partial", pages_visited=visited, successful_pages=successful
        )


@pytest.mark.parametrize(
    ("failed_sections", "successful_pages", "expected"),
    [
        ((), [HOME, TEAM], "completed"),
        (("contact_points",), [HOME, TEAM], "partial"),
        (SECTIONS, [HOME, TEAM], "failed"),
        (SECTIONS, [], "failed"),
    ],
)
def test_processing_status_must_match_the_outcome(
    failed_sections: tuple[str, ...], successful_pages: list[str], expected: str
) -> None:
    payload = profile_payload()
    for name in failed_sections:
        payload[name] = empty_section(name, "failed")
    payload["crawl_metadata"]["successful_pages"] = successful_pages

    for status in ("completed", "partial", "failed"):
        payload["crawl_metadata"]["processing_status"] = status
        if status == expected:
            CompanyProfile.model_validate(payload)
        else:
            with pytest.raises(ValidationError, match=f"must be '{expected}'"):
                CompanyProfile.model_validate(payload)


def test_failed_page_makes_the_result_partial() -> None:
    payload = profile_payload()
    payload["crawl_metadata"]["pages_visited"].append("https://acme.com/broken")

    with pytest.raises(ValidationError, match="must be 'partial'"):
        CompanyProfile.model_validate(payload)

    payload["crawl_metadata"]["processing_status"] = "partial"
    CompanyProfile.model_validate(payload)


@pytest.mark.parametrize("name", SECTIONS)
def test_evidence_must_cite_a_loaded_page(name: str) -> None:
    payload = profile_payload()
    data = payload[name]["data"]
    fact = data if name == "company_overview" else data[0]
    fact["evidence"] = evidence("https://acme.com/invented")

    with pytest.raises(ValidationError, match="not loaded: https://acme.com/invented"):
        CompanyProfile.model_validate(payload)


def test_confidence_basis_shows_only_what_was_measured() -> None:
    basis = {"evidence_coverage": 1.0, "validation_pass_rate": 0.5}

    assert ConfidenceBasis(**basis).model_dump() == basis
    assert ConfidenceBasis(**basis, crawl_coverage=0.0).model_dump()["crawl_coverage"] == 0.0


CLAIM = {"source_id": "S1", "quote": "Some words"}


def test_claims_accept_doubtful_values_for_later_checks() -> None:
    contact = {**CLAIM, "email": "not an address"}
    leader = {**CLAIM, "name": "?", "role": "", "linkedin_url": "nonsense"}

    claims = ExtractedClaims(
        company_overview=[], target_audience=[], contact_points=[contact], leadership=[leader]
    )

    assert claims.contact_points[0].email == "not an address"


@pytest.mark.parametrize(
    "change",
    [
        {"confidence_score": 0.9},
        {"leadership": None},
        {"leadership": [CLAIM]},
        {"contact_points": [{**CLAIM, "email": "a@acme.com", "source_url": "https://acme.com"}]},
    ],
)
def test_claims_of_the_wrong_form_are_rejected(change: dict[str, Any]) -> None:
    empty: dict[str, Any] = {
        "company_overview": [],
        "target_audience": [],
        "contact_points": [],
        "leadership": [],
    }
    ExtractedClaims.model_validate(empty)

    with pytest.raises(ValidationError):
        ExtractedClaims.model_validate(empty | change)
