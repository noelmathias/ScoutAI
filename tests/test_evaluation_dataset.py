"""Tests for the rules of a gold dataset, and for reading the input files."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.dataset import (
    BenchmarkError,
    FactCategory,
    GoldDataset,
    VerificationStatus,
    load_dataset,
)
from app.evaluation.predictions import (
    RejectedClaims,
    fingerprint,
    load_profiles,
    load_rejected_claims,
)
from app.schemas import CompanyProfile
from tests.evaluation_builders import (
    DOMAIN,
    HOME,
    JANE,
    VERIFIED,
    dataset_payload,
    fact_payload,
    make_dataset,
    make_profile,
    profile_payload,
)


def save(path: Path, content: Any) -> Path:
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


# --- The dataset -------------------------------------------------------------


def test_valid_dataset_is_loaded(tmp_path: Path) -> None:
    dataset = load_dataset(save(tmp_path / "gold.json", dataset_payload()))
    assert dataset == make_dataset()
    assert dataset.count(VerificationStatus.VERIFIED) == VERIFIED
    assert dataset.count(VerificationStatus.PENDING) == 1
    assert dataset.count(VerificationStatus.UNAVAILABLE) == 1
    assert len(dataset.facts_of(DOMAIN)) == len(dataset.facts)
    assert dataset.facts_of("other.com") == []


def test_dataset_may_have_a_company_without_facts() -> None:
    assert make_dataset(facts=[]).facts_of(DOMAIN) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source_url": None}, "needs a source and a quotation"),
        ({"quote": None}, "needs a source and a quotation"),
        ({"quote": "  "}, "at least 1 character"),
        ({"value": None}, "a value is required"),
        ({"source_url": "https://example.org/acme"}, "not on the company's own website"),
        ({"source_url": "https://acme.com.example.org/"}, "not on the company's own website"),
        ({"source_url": "acme.com"}, "valid URL"),
        ({"status": "probably"}, "Input should be"),
        ({"category": "revenue"}, "Input should be"),
        ({"company_domain": "https://acme.com"}, "should match pattern"),
        ({"company_domain": "other.com", "source_url": "https://other.com/"}, "unlisted companies"),
        ({"id": "Not a slug"}, "should match pattern"),
        ({"notes": ""}, "at least 1 character"),
        ({"person": "Jane Doe"}, "other facts have none"),
        ({"confidence": 1}, "Extra inputs are not permitted"),
        ({"status": "unavailable"}, "an unavailable fact has no value"),
        ({"status": "unavailable", "value": None}, "an unavailable fact has no value"),
        ({"category": "company_overview"}, "needs the phrases"),
        ({"category": "contact_email"}, "not a valid email address"),
        ({"category": "contact_email", "value": "a@acme.com", "aliases": ["b"]}, "no aliases"),
        ({"category": "leader_title"}, "titles and LinkedIn profiles need a person"),
        ({"category": "leader_title", "person": "Nobody Known"}, "no leader_name fact"),
        ({"category": "linkedin_profile", "person": "Jane Doe", "value": HOME}, "a profile URL"),
    ],
)
def test_facts_that_break_a_rule_are_refused(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    payload = dataset_payload()
    payload["facts"].append(fact_payload("target_audience", "Pharmacies") | changes)
    with pytest.raises(BenchmarkError, match=message):
        load_dataset(save(tmp_path / "gold.json", payload))


@pytest.mark.parametrize(
    ("category", "value", "extra"),
    [
        ("target_audience", "small CLINICS", {}),  # The value of another fact.
        ("target_audience", "Clinics", {}),  # An alias of another fact.
        ("target_audience", "Pharmacies", {"aliases": ["hospitals"]}),
        ("contact_email", "SALES@acme.com", {}),
        ("leader_name", "Jane  Doe", {}),
        ("leader_title", "CEO", {"person": "Jane Doe"}),
        ("linkedin_profile", f"{JANE}/", {"person": "Jane Doe"}),
    ],
)
def test_a_wording_cannot_stand_for_two_facts(
    category: str, value: str, extra: dict[str, Any]
) -> None:
    fact = fact_payload(category, value, **extra) | {"id": "second"}
    with pytest.raises(ValueError, match="accepted for two facts"):
        make_dataset(facts=[*dataset_payload()["facts"], fact])


def test_two_people_may_have_the_same_title() -> None:
    fact = fact_payload("leader_title", "CEO", person="John Roe", id="second", status="pending")
    assert make_dataset(facts=[*dataset_payload()["facts"], fact])


def test_ids_and_companies_are_unique() -> None:
    payload = dataset_payload()
    with pytest.raises(ValueError, match="fact IDs are used twice"):
        make_dataset(facts=[*payload["facts"], payload["facts"][0]])
    with pytest.raises(ValueError, match="companies are listed twice"):
        make_dataset(companies=payload["companies"] * 2)


@pytest.mark.parametrize(
    "key", ["schema_version", "captured_on", "scope", "method", "selection_rules", "companies"]
)
def test_nothing_that_explains_the_dataset_can_be_left_out(key: str) -> None:
    payload = dataset_payload()
    del payload[key]
    with pytest.raises(ValueError, match="Field required"):
        GoldDataset.model_validate(payload)


def test_message_names_the_place_and_not_too_many_problems(tmp_path: Path) -> None:
    payload = dataset_payload()
    payload["facts"] = [{}]
    with pytest.raises(BenchmarkError) as error:
        load_dataset(save(tmp_path / "gold.json", payload))
    message = str(error.value)
    assert message.startswith("gold.json is not valid:\n  facts.0.id: Field required")
    assert message.count("\n") == 6 and message.endswith("more")
    assert str(tmp_path) not in message


@pytest.mark.parametrize("content", ["", "{", "[]", "null", '"text"', "\xff"])
def test_files_that_are_no_dataset_are_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "gold.json"
    path.write_bytes(content.encode("latin-1"))
    with pytest.raises(BenchmarkError, match="gold.json is not valid"):
        load_dataset(path)


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkError, match="gold.json cannot be read: No such file"):
        load_dataset(tmp_path / "gold.json")


def test_all_fields_have_a_name_in_the_dataset() -> None:
    categories = {fact.category for fact in make_dataset().facts}
    assert categories == set(FactCategory)


# --- The predictions ---------------------------------------------------------


def test_profiles_are_found_by_their_domain(tmp_path: Path) -> None:
    payload = [profile_payload(), profile_payload(domain="www.other.com")]
    profiles = load_profiles(save(tmp_path / "output.json", payload))
    assert list(profiles) == [DOMAIN, "other.com"]


def test_no_profiles_are_valid(tmp_path: Path) -> None:
    assert load_profiles(save(tmp_path / "output.json", [])) == {}


def without(name: str) -> dict[str, Any]:
    return {key: value for key, value in profile_payload().items() if key != name}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({}, "expected a list"),
        ([{}], "website_url: Field required"),
        ([without("leadership")], "leadership: Field required"),
        ([without("confidence_score")], "confidence_score: Field required"),
        ([profile_payload() | {"confidence_score": 1.5}], "less than or equal to 1"),
        ([profile_payload(), profile_payload(domain="www.acme.com")], "two profiles of acme.com"),
    ],
)
def test_invalid_profiles_are_refused(tmp_path: Path, content: Any, message: str) -> None:
    with pytest.raises(BenchmarkError, match=message):
        load_profiles(save(tmp_path / "output.json", content))


def profile_with_rates(passed: float = 0.78, cited: float = 0.89) -> CompanyProfile:
    """Return the profile of a run with 9 claims, of which 2 were rejected."""
    payload = profile_payload()
    payload["confidence_basis"] = {"validation_pass_rate": passed, "evidence_coverage": cited}
    return CompanyProfile.model_validate(payload)


def metrics_payload(**claims: int) -> dict[str, Any]:
    counts = {"claims": 9, "supported": 7, "rejected": 2, "quotations_verified": 8}
    company = {"website_url": HOME, "claims": counts | {"added_by_program": 0} | claims}
    return {"llm_model": "any", "companies": [company | {"error": None}]}


def test_metrics_without_a_fingerprint_have_to_fit_the_profiles(tmp_path: Path) -> None:
    path = save(tmp_path / "metrics.json", metrics_payload())
    rejected = load_rejected_claims(path, {DOMAIN: profile_with_rates()})
    assert rejected == RejectedClaims({DOMAIN: 2}, names_predictions=False)


def test_rejected_claims_about_optional_pages_do_not_count_in_the_pass_rate(tmp_path: Path) -> None:
    path = save(tmp_path / "metrics.json", metrics_payload(rejected_optional=1))

    fitting = load_rejected_claims(path, {DOMAIN: profile_with_rates(passed=0.88)})  # 7 of 8

    assert fitting.counts == {DOMAIN: 2}  # Both are still reported.
    with pytest.raises(BenchmarkError, match="belongs to another run"):
        load_rejected_claims(path, {DOMAIN: profile_with_rates(passed=0.78)})  # 7 of 9


def test_more_optional_rejections_than_rejections_are_refused(tmp_path: Path) -> None:
    path = save(tmp_path / "metrics.json", metrics_payload(rejected_optional=3))

    with pytest.raises(BenchmarkError, match="rejected_optional is 3, but rejected is only 2"):
        load_rejected_claims(path, {DOMAIN: profile_with_rates()})


def test_metrics_with_the_fingerprint_of_the_profiles_name_them(tmp_path: Path) -> None:
    profile = profile_with_rates()
    metrics = metrics_payload() | {"predictions": fingerprint([profile])}
    rejected = load_rejected_claims(save(tmp_path / "metrics.json", metrics), {DOMAIN: profile})
    assert rejected == RejectedClaims({DOMAIN: 2}, names_predictions=True)


def test_metrics_with_another_fingerprint_are_refused(tmp_path: Path) -> None:
    """The counts fit, but the profile differs in something else."""
    metrics = metrics_payload() | {"predictions": fingerprint([profile_with_rates()])}
    path = save(tmp_path / "metrics.json", metrics)
    other = profile_with_rates().model_copy(update={"confidence_score": 0.1})
    with pytest.raises(BenchmarkError, match="belongs to other predictions"):
        load_rejected_claims(path, {DOMAIN: other})


@pytest.mark.parametrize(
    "claims",
    [
        {"claims": 106, "rejected": 99},
        {"supported": 6, "rejected": 3},
        {"quotations_verified": 9},
        {"added_by_program": 3},
        {"claims": 0, "supported": 0, "rejected": 0, "quotations_verified": 0},
    ],
)
@pytest.mark.parametrize("has_fingerprint", [False, True])
def test_arbitrary_counts_are_refused(
    tmp_path: Path, claims: dict[str, int], has_fingerprint: bool
) -> None:
    profile, metrics = profile_with_rates(), metrics_payload(**claims)
    if has_fingerprint:
        metrics["predictions"] = fingerprint([profile])
    with pytest.raises(BenchmarkError, match="belongs to another run: its claims about acme.com"):
        load_rejected_claims(save(tmp_path / "metrics.json", metrics), {DOMAIN: profile})


def test_addresses_that_the_program_added_count_as_claims(tmp_path: Path) -> None:
    path = save(tmp_path / "metrics.json", metrics_payload(added_by_program=1))
    profile = profile_with_rates(passed=0.8, cited=0.9)
    assert load_rejected_claims(path, {DOMAIN: profile}).counts == {DOMAIN: 2}


def test_run_without_any_claims_has_rates_of_zero(tmp_path: Path) -> None:
    nothing = dict.fromkeys(("claims", "supported", "rejected", "quotations_verified"), 0)
    path = save(tmp_path / "metrics.json", metrics_payload(**nothing))
    profile = profile_with_rates(passed=0, cited=0)
    assert load_rejected_claims(path, {DOMAIN: profile}).counts == {DOMAIN: 0}


def test_metrics_about_other_companies_are_refused(tmp_path: Path) -> None:
    path = save(tmp_path / "metrics.json", metrics_payload())
    profile = profile_with_rates()
    for profiles in ({}, {"other.com": profile}, {DOMAIN: profile, "other.com": profile}):
        with pytest.raises(BenchmarkError, match="about other companies"):
            load_rejected_claims(path, profiles)
    twice = metrics_payload()
    twice["companies"] *= 2
    with pytest.raises(BenchmarkError, match="about other companies"):
        load_rejected_claims(save(path, twice), {DOMAIN: profile})


@pytest.mark.parametrize("content", [[], {}, {"companies": [{"website_url": HOME}]}])
def test_invalid_metrics_are_refused(tmp_path: Path, content: Any) -> None:
    with pytest.raises(BenchmarkError, match="metrics.json is not valid"):
        load_rejected_claims(
            save(tmp_path / "metrics.json", content), {DOMAIN: make_profile()}
        )
