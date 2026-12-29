"""Tests for comparing profiles with the gold facts."""

from collections.abc import Sequence
from typing import Any

import pytest

from app.evaluation.dataset import FactCategory, GoldDataset
from app.evaluation.matching import CompanyMatch, MissReason, Verdict, match_company
from app.evaluation.scoring import Counts, count_fields
from app.schemas import CompanyProfile
from tests.evaluation_builders import (
    HOME,
    HOME_QUOTE,
    JANE,
    PRESS,
    SUMMARY,
    TEAM,
    VERIFIED,
    captured_page,
    dataset_payload,
    fact_payload,
    make_dataset,
    make_profile,
    make_sources,
    person,
)

OVERVIEW, AUDIENCE, EMAIL = (
    FactCategory.OVERVIEW,
    FactCategory.AUDIENCE,
    FactCategory.EMAIL,
)
LEADER, TITLE, LINKEDIN = FactCategory.LEADER, FactCategory.TITLE, FactCategory.LINKEDIN
PERFECT = {
    OVERVIEW: Counts(3),
    AUDIENCE: Counts(2),
    EMAIL: Counts(2),
    LEADER: Counts(2),
    TITLE: Counts(2),
    LINKEDIN: Counts(1),
}


def match(
    profile: CompanyProfile | None = None, dataset: GoldDataset | None = None, **changes: Any
) -> CompanyMatch:
    dataset = dataset or make_dataset()
    profile = profile or make_profile(**changes)
    return match_company(dataset.companies[0], dataset.facts, profile, make_sources())


def without_facts(*categories: FactCategory) -> GoldDataset:
    facts = [f for f in dataset_payload()["facts"] if f["category"] not in categories]
    return make_dataset(facts=facts)


def outcomes(result: CompanyMatch, verdict: Verdict) -> list[tuple[str, str, str | None]]:
    return [(s.field, s.value, s.reason) for s in result.statements if s.verdict is verdict]


def missed(result: CompanyMatch) -> dict[str, MissReason]:
    return {fact.fact_id: fact.reason for fact in result.missed}


# --- Exact matches and aliases -----------------------------------------------


def test_perfect_profile_has_every_fact_and_nothing_else() -> None:
    result = match()
    assert count_fields(result) == PERFECT
    assert sum(counts.true_positives for counts in PERFECT.values()) == VERIFIED
    assert result.missed == []
    assert result.abstentions == ["linkedin-profile-john-roe-none"]


@pytest.mark.parametrize(
    "changes",
    [
        {"audience": ["SMALL  clinics", "hospitals."]},
        {"audience": ["Hospitals", "Clinics"]},  # An alias, and another order.
        {"emails": ["Sales@Acme.com", "jobs@acme.com"]},
        {"leaders": [person("John Roe", "CTO"), person("jane doe", "ceo", JANE)]},
        {
            "leaders": [
                person("Jane Doe", "Chief Executive Officer", "https://uk.linkedin.com/in/JaneDoe"),
                person("John Roe", "CTO"),
            ]
        },
        {"summary": "With reminders, clinics book more appointments. A scheduling platform."},
    ],
)
def test_approved_wordings_are_correct(changes: dict[str, Any]) -> None:
    result = match(**changes)
    counts = count_fields(result)
    assert {field: own.true_positives for field, own in counts.items()} == {
        field: own.true_positives for field, own in PERFECT.items()
    }
    assert result.missed == []


@pytest.mark.parametrize(
    "segment", ["Small clinic owners", "Smal clinics", "Clinic", "Clinics and hospitals"]
)
def test_similar_wordings_are_not_accepted(segment: str) -> None:
    result = match(audience=[segment, "Hospitals"])
    assert count_fields(result)[AUDIENCE] == Counts(1, 1, 1)
    assert outcomes(result, Verdict.INCORRECT) == [(AUDIENCE, segment, "not in the benchmark")]


# --- False positives and false negatives -------------------------------------


@pytest.mark.parametrize(
    ("changes", "field", "value"),
    [
        ({"audience": ["small clinics", "Hospitals", "Airlines"]}, AUDIENCE, "Airlines"),
        (
            {"emails": ["sales@acme.com", "jobs@acme.com", "ceo@acme.com"]},
            EMAIL,
            "ceo@acme.com",
        ),
        ({"summary": f"{SUMMARY[:-1]} and pet insurance."}, OVERVIEW, "pet insurance"),
    ],
)
def test_statement_that_the_benchmark_lacks_is_a_false_positive(
    changes: dict[str, Any], field: FactCategory, value: str
) -> None:
    result = match(**changes)
    expected = PERFECT[field] + Counts(false_positives=1)
    assert count_fields(result) == PERFECT | {field: expected}
    assert outcomes(result, Verdict.INCORRECT) == [(field, value, "not in the benchmark")]


@pytest.mark.parametrize(
    ("changes", "field", "fact_id"),
    [
        ({"audience": ["small clinics"]}, AUDIENCE, "target-audience-hospitals"),
        ({"emails": ["sales@acme.com"]}, EMAIL, "contact-email-jobs-acme-com"),
        (
            {"summary": "A scheduling platform. It books appointments."},
            OVERVIEW,
            "company-overview-acme-sends-reminders",
        ),
    ],
)
def test_fact_that_the_profile_lacks_is_a_false_negative(
    changes: dict[str, Any], field: FactCategory, fact_id: str
) -> None:
    result = match(**changes)
    found = PERFECT[field].true_positives - 1
    assert count_fields(result) == PERFECT | {field: Counts(found, 0, 1)}
    assert missed(result) == {fact_id: MissReason.OVERLOOKED}


def test_a_fact_counts_only_once() -> None:
    result = match(audience=["small clinics", "Clinics", "Hospitals"])
    assert count_fields(result)[AUDIENCE] == Counts(2, 1, 0)
    assert outcomes(result, Verdict.INCORRECT) == [
        (AUDIENCE, "Clinics", "repeats 'Small clinics'")
    ]


def test_empty_profile_misses_everything() -> None:
    result = match(summary=None, audience=[], emails=[], leaders=[])
    assert result.statements == []
    assert len(result.missed) == VERIFIED
    assert set(missed(result).values()) == {MissReason.OVERLOOKED}
    assert result.abstentions == []  # The person is missing, not only the profile.


# --- Leadership --------------------------------------------------------------


def leaders(*members: dict[str, Any]) -> CompanyMatch:
    return match(leaders=[*members, person("John Roe", "CTO")])


def test_wrong_title_is_wrong_although_the_name_is_right() -> None:
    result = leaders(person("Jane Doe", "CFO", JANE))
    counts = count_fields(result)
    assert counts[LEADER] == Counts(2)
    assert counts[TITLE] == Counts(1, 1, 1)
    assert counts[LINKEDIN] == Counts(1)
    assert outcomes(result, Verdict.INCORRECT) == [(TITLE, "CFO", "the benchmark says 'CEO'")]
    assert missed(result) == {"leader-title-jane-doe-ceo": MissReason.OTHER_VALUE}


@pytest.mark.parametrize("title", ["Deputy CEO", "CEO of Europe", "Former CEO", "CTO"])
def test_title_has_to_be_the_same_position(title: str) -> None:
    assert count_fields(leaders(person("Jane Doe", title, JANE)))[TITLE] == Counts(1, 1, 1)


def test_missing_title_is_missed_but_not_wrong() -> None:
    result = leaders(person("Jane Doe", None, JANE))
    assert count_fields(result) == PERFECT | {TITLE: Counts(1, 0, 1)}
    assert missed(result) == {"leader-title-jane-doe-ceo": MissReason.OVERLOOKED}


def test_right_title_does_not_help_a_wrong_name() -> None:
    result = leaders(person("Janet Doe", "CEO", JANE))
    counts = count_fields(result)
    assert (counts[LEADER], counts[TITLE], counts[LINKEDIN]) == (
        Counts(1, 1, 1),
        Counts(1, 1, 1),
        Counts(0, 1, 1),
    )


def test_swapped_titles_are_both_wrong() -> None:
    result = match(leaders=[person("Jane Doe", "CTO", JANE), person("John Roe", "CEO")])
    assert count_fields(result)[TITLE] == Counts(0, 2, 2)


def test_profile_of_someone_else_is_wrong() -> None:
    result = leaders(person("Jane Doe", "CEO", "https://www.linkedin.com/in/janedoe2"))
    assert count_fields(result)[LINKEDIN] == Counts(0, 1, 1)
    assert missed(result) == {"linkedin-profile-jane-doe-https-www-linkedin-com-in-janedoe": (
        MissReason.OTHER_VALUE
    )}


def test_person_who_is_named_twice_counts_once() -> None:
    result = leaders(person("Jane Doe", "CEO", JANE), person("Jane Doe", "Chief Executive Officer"))
    counts = count_fields(result)
    assert counts[LEADER] == counts[TITLE] == Counts(2, 1, 0)


# --- What the benchmark cannot tell ------------------------------------------


def test_open_question_is_neither_right_nor_wrong() -> None:
    result = match(audience=["small clinics", "Hospitals", "Dentists"])
    assert count_fields(result) == PERFECT
    assert outcomes(result, Verdict.NOT_SCORED) == [
        (AUDIENCE, "Dentists", "an open question in the benchmark")
    ]


def test_value_for_something_unpublished_is_wrong() -> None:
    result = match(leaders=[person("Jane Doe", "CEO", JANE), person("John Roe", "CTO", JANE + "2")])
    assert count_fields(result)[LINKEDIN] == Counts(1, 1, 0)
    assert result.abstentions == []


@pytest.mark.parametrize("category", [AUDIENCE, EMAIL, OVERVIEW])
def test_field_without_any_gold_fact_is_not_scored(category: FactCategory) -> None:
    result = match(dataset=without_facts(category))
    assert count_fields(result) == PERFECT | {category: Counts()}
    assert {field for field, *_ in outcomes(result, Verdict.NOT_SCORED)} == {category}


def test_empty_gold_set_gives_no_scores_at_all() -> None:
    result = match(dataset=make_dataset(facts=[]))
    assert {statement.verdict for statement in result.statements} == {Verdict.NOT_SCORED}
    assert set(count_fields(result).values()) == {Counts()}


def test_person_of_an_open_question_is_not_scored() -> None:
    facts = dataset_payload()["facts"]
    facts += [
        fact_payload("leader_name", "Kim Poe", status="pending"),
        fact_payload("leader_title", "COO", person="Kim Poe", status="pending"),
    ]
    result = match(
        dataset=make_dataset(facts=facts),
        leaders=[
            person("Jane Doe", "CEO", JANE),
            person("John Roe", "CTO"),
            person("Kim Poe", "CFO", JANE + "3"),
        ],
    )
    assert count_fields(result) == PERFECT
    assert len(outcomes(result, Verdict.NOT_SCORED)) == 3


# --- Why something is missing ------------------------------------------------


@pytest.mark.parametrize(
    ("section", "fields"),
    [
        ("company_overview", {OVERVIEW}),
        ("target_audience", {AUDIENCE}),
        ("contact_points", {EMAIL}),
        ("leadership", {LEADER, TITLE, LINKEDIN}),
    ],
)
def test_failed_section_misses_its_facts(section: str, fields: set[FactCategory]) -> None:
    result = match(failed=[section])
    counts = count_fields(result)
    for field in FactCategory:
        expected = PERFECT[field]
        if field in fields:
            expected = Counts(false_negatives=expected.true_positives)
        assert counts[field] == expected
    assert set(missed(result).values()) == {MissReason.FAILED}
    assert bool(result.abstentions) == (section != "leadership")


def test_failed_company_misses_everything_and_gets_no_credit() -> None:
    sections = ["company_overview", "target_audience", "contact_points", "leadership"]
    result = match(failed=sections, visited=[])
    assert len(result.missed) == VERIFIED
    assert set(missed(result).values()) == {MissReason.FAILED}
    assert result.abstentions == []


def test_company_without_a_profile_misses_everything() -> None:
    dataset = make_dataset()
    result = match_company(dataset.companies[0], dataset.facts, None, make_sources())
    assert len(result.missed) == VERIFIED
    assert set(missed(result).values()) == {MissReason.NO_PROFILE}
    assert (result.statements, result.abstentions) == ([], [])


@pytest.mark.parametrize(
    ("found", "visited", "expected"),
    [
        ({}, [HOME, TEAM, PRESS], MissReason.OVERLOOKED),
        ({}, [HOME, TEAM], MissReason.PAGE_NOT_VISITED),
        ({"mentions": ["Pharmacies"]}, [HOME, TEAM], MissReason.NAMED_ELSEWHERE),
        ({"mentions": ["Pharmacies"]}, [HOME], MissReason.PAGE_NOT_VISITED),
        (
            {"quotations": [{"text": "Used by pharmacies", "place": "text"}]},
            [HOME, TEAM],
            MissReason.NAMED_ELSEWHERE,
        ),
    ],
)
def test_reason_tells_where_a_fact_was_lost(
    found: dict[str, Any], visited: Sequence[str], expected: MissReason
) -> None:
    fact = fact_payload("target_audience", "Pharmacies", source_url=PRESS)
    dataset = make_dataset(facts=[*dataset_payload()["facts"], fact])
    sources = make_sources(captured_page(TEAM, **found))
    profile = make_profile(visited=visited, leaders=[], emails=[])
    result = match_company(dataset.companies[0], dataset.facts, profile, sources)
    assert missed(result)["target-audience-pharmacies"] is expected


def test_address_behind_a_link_is_named_elsewhere() -> None:
    fact = fact_payload("contact_email", "info@acme.com", source_url=PRESS)
    dataset = make_dataset(facts=[*dataset_payload()["facts"], fact])
    link = {"text": "here", "url": "mailto:info@acme.com"}
    for links, expected in (
        ([link], MissReason.NAMED_ELSEWHERE),
        ([], MissReason.PAGE_NOT_VISITED),
    ):
        sources = make_sources(captured_page(TEAM, links=links))
        result = match_company(dataset.companies[0], dataset.facts, make_profile(), sources)
        assert missed(result) == {"contact-email-info-acme-com": expected}


def test_overview_names_claims_and_not_only_words() -> None:
    result = match(summary="Acme is a scheduling platform. Acme never books appointments.")
    assert count_fields(result)[OVERVIEW] == Counts(1, 1, 2)
    correct = [value for field, value, _ in outcomes(result, Verdict.CORRECT) if field is OVERVIEW]
    assert correct == ["Acme is a scheduling platform"]


def test_open_claim_of_an_overview_is_neither_right_nor_wrong() -> None:
    claim = fact_payload(
        "company_overview",
        "Acme is a payroll tool",
        aliases=["payroll"],
        quote=HOME_QUOTE,
        status="pending",
    )
    dataset = make_dataset(facts=[*dataset_payload()["facts"], claim])
    result = match(dataset=dataset, summary=f"{SUMMARY[:-1]} and payroll.")
    assert count_fields(result) == PERFECT
    assert outcomes(result, Verdict.NOT_SCORED)[0][1] == "Acme is a payroll tool"
