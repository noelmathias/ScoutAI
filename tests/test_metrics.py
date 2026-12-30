"""Tests for the run metrics."""

import pytest
from builders import make_company, make_navigation, make_page

from app.candidates import find_candidates
from app.llm import LlmUsage
from app.metrics import (
    CandidateMetrics,
    ClaimMetrics,
    CompanyMetrics,
    LlmMetrics,
    summarise_run,
)
from app.prompt import number_sources
from app.schemas import ExtractedFacts
from app.urls import brand_pattern
from app.validator import CheckedClaim, Rejection, ValidationReport

NO_FACTS = ExtractedFacts(
    company_overview=None, target_audience=[], contact_points=[], leadership=[]
)


def usage(tokens: int = 100) -> LlmUsage:
    return LlmUsage(
        prompt_tokens=tokens,
        completion_tokens=10,
        load_seconds=1.5,
        prompt_seconds=2.25,
        generation_seconds=1.0,
        total_seconds=4.75,
    )


def company(succeeded: bool = True, claims: int = 4, verified: int = 3) -> CompanyMetrics:
    checked = [
        CheckedClaim(
            "leadership",
            f"person {number}",
            is_supported=number < verified - 1,
            is_verified=number < verified,
        )
        for number in range(claims)
    ]
    report = ValidationReport(
        NO_FACTS,
        checked=checked,
        rejections=[Rejection("leadership", "Jack Black, CEO", "not on the page")],
    )
    return CompanyMetrics(
        website_url="https://acme.com/",
        extraction_succeeded=succeeded,
        error=None if succeeded else "Timeout",
        content=None,
        llm=LlmMetrics.of([usage()] if succeeded else []),
        claims=ClaimMetrics.of(report),
    )


def test_measurements_of_several_answers_are_added() -> None:
    total = LlmMetrics.of([usage(100), usage(200)])

    assert (total.answers, total.prompt_tokens, total.completion_tokens) == (2, 300, 20)
    assert (total.load_seconds, total.prompt_seconds, total.total_seconds) == (3.0, 4.5, 9.5)


def test_claims_are_counted_with_the_reasons_for_rejection() -> None:
    claims = company().claims

    assert (claims.claims, claims.supported, claims.rejected) == (4, 2, 2)
    assert claims.evidence_verification_rate == 0.75
    assert claims.rejections[0].reason == "not on the page"


def test_overlooked_candidates_are_listed_by_section() -> None:
    page = make_page("Acme is a calendar for schools.\n\nJane Doe, General Counsel of Acme")
    candidates = find_candidates(number_sources(make_company(page)), brand_pattern("acme.com"))

    metrics = CandidateMetrics.of(candidates, NO_FACTS)

    assert (metrics.people, metrics.groups, metrics.coverage) == (1, 1, 0.0)
    assert metrics.left_out == ["leadership: Jane Doe, General Counsel", "target_audience: schools"]


def test_verification_rate_without_claims_is_unknown_rather_than_zero() -> None:
    assert company(claims=0, verified=0).claims.evidence_verification_rate is None


def test_run_adds_up_successes_and_failures() -> None:
    run = summarise_run([company(), company(succeeded=False, claims=0, verified=0)], "m:1b", 12.34)

    totals = run.totals
    assert (totals.companies, totals.extractions_succeeded, totals.extractions_failed) == (2, 1, 1)
    assert (totals.claims, totals.claims_supported, totals.claims_rejected) == (4, 2, 2)
    assert totals.evidence_verification_rate == 0.75
    assert totals.llm.prompt_tokens == 100
    assert run.wall_seconds == 12.3


def test_cost_is_zero_but_not_presented_as_free() -> None:
    run = summarise_run([], "m:1b", 0)

    assert run.external_api_cost_usd == 0
    assert "electricity and hardware costs are not calculated" in run.cost_note


@pytest.mark.parametrize("field", ["load_seconds", "prompt_seconds", "generation_seconds"])
def test_every_phase_of_the_inference_is_reported(field: str) -> None:
    assert getattr(LlmMetrics.of([usage()]), field) > 0


def test_searches_are_counted_and_their_cost_is_not_presented_as_zero() -> None:
    searched = company().model_copy(update={"navigation": make_navigation(searches=2)})

    run = summarise_run([searched, company()], "m:1b", 0)

    assert run.totals.searches == 2
    assert run.external_api_cost_usd is None
    assert "SerpApi" in run.cost_note
