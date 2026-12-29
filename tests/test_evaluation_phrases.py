"""Tests for finding claims in free text."""

import pytest

from app.evaluation.phrases import contains_phrase, read_claims

CLAIMS = [["scheduling platform"], ["books appointments", "book ... appointments"], ["reminders"]]


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("The Scheduling Platform.", "scheduling platform"),
        ("Jane Doe, CEO/Co-Founder of Acme", "CEO & Co-Founder"),
        ("build, test, and deploy", "build test and deploy"),
        ("design, test, and govern APIs", "design ... APIs"),
        ("Acme’s tools", "Acme's tools"),
    ],
)
def test_phrases_are_found_whatever_stands_between_the_words(text: str, phrase: str) -> None:
    assert contains_phrase(text, phrase)


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("rescheduling platform", "scheduling platform"),  # Parts of words.
        ("scheduling platforms", "scheduling platform"),
        ("platform for scheduling", "scheduling platform"),  # Another order.
        ("scheduling and billing platform", "scheduling platform"),  # A word in between.
        ("CTO and co-founder", "CEO and co-founder"),
        ("Vice", "Vice President"),
        ("anything", ""),
        ("", "anything"),
    ],
)
def test_other_words_are_not_the_phrase(text: str, phrase: str) -> None:
    assert not contains_phrase(text, phrase)


def test_every_claim_is_found_once() -> None:
    text = "Acme is a scheduling platform. It books appointments, sends reminders and reminders."
    reading = read_claims(text, CLAIMS, names=["Acme"])
    assert reading.found == [0, 1, 2]
    assert reading.unexplained == ["sends"]


def test_one_of_the_phrases_is_enough() -> None:
    assert read_claims("Clinics book their appointments online.", CLAIMS).found == [1]


def test_a_known_claim_separates_the_statements_around_it() -> None:
    reading = read_claims("Payroll scheduling platform insurance.", CLAIMS)
    assert reading.unexplained == ["payroll", "insurance"]


def test_a_gap_does_not_reach_into_the_next_sentence() -> None:
    assert read_claims("Clinics book rooms. Appointments are free.", CLAIMS).found == []


def test_statements_that_nobody_has_verified_are_returned_one_by_one() -> None:
    text = "Acme is a scheduling platform with payroll, tax advice and pet insurance."
    reading = read_claims(text, CLAIMS, names=["Acme"])
    assert reading.found == [0]
    assert reading.unexplained == ["payroll", "tax advice", "pet insurance"]


@pytest.mark.parametrize(
    "text",
    [
        "Acme is not a scheduling platform.",
        "Acme isn't a scheduling platform.",
        "Acme never was a scheduling platform.",
        "Works without a scheduling platform.",
    ],
)
def test_a_denied_claim_is_not_made(text: str) -> None:
    reading = read_claims(text, CLAIMS, names=["Acme"])
    assert reading.found == []
    assert any("scheduling" in words for words in reading.unexplained)


FEATURES = [["authentication"], ["storage"], ["edge functions"]]


@pytest.mark.parametrize(
    "text",
    [
        "Acme has no authentication, storage or edge functions.",
        "Acme has no authentication, storage, and edge functions.",
        "Acme lacks authentication and storage.",
        "Acme is lacking authentication, edge functions and storage.",
        "Acme does not offer authentication or provide storage.",
        "Acme has neither authentication nor storage.",
        "Acme works without authentication, storage and edge functions.",
        "Acme does everything except authentication and storage.",
        "Acme fails to provide authentication and storage.",
        "Acme has none of these: authentication, storage, edge functions.",
        "Acme not only lacks authentication but also storage.",
        "Acme doesn't offer authentication and get storage.",
        "Acme doesn't offer authentication and have storage.",
    ],
)
def test_a_denied_list_has_no_claims_at_all(text: str) -> None:
    reading = read_claims(text, FEATURES, names=["Acme"])
    assert reading.found == []
    assert reading.unexplained


@pytest.mark.parametrize(
    ("text", "unexplained"),
    [
        ("Acme offers not only authentication but also storage.", []),
        ("Acme doesn't just offer authentication, it offers storage.", []),
        ("Acme is a no-code tool with authentication and storage.", ["no-code"]),
        ("Acme never sleeps: it offers authentication and storage.", ["never sleeps"]),
        ("Acme has no downtime: every team has authentication and storage.", ["no downtime"]),
    ],
)
def test_confirmed_claims_are_found_although_they_follow_a_no(
    text: str, unexplained: list[str]
) -> None:
    reading = read_claims(text, FEATURES, names=["Acme"])
    assert (reading.found, reading.unexplained) == ([0, 1], unexplained)


@pytest.mark.parametrize(
    "text",
    [
        "It needs no paper, and sends reminders.",
        "It needs no paper but has reminders.",
        "It lacks payroll and offers reminders.",
        "Without paper, clinics get reminders.",
        "It not only lacks payroll but also offers reminders.",
        "It needs no paper: it mails reminders.",
        "It has no payroll; reminders are free.",
        "It has no payroll. Reminders are free.",
    ],
)
def test_a_negation_ends_with_its_statement(text: str) -> None:
    assert read_claims(text, CLAIMS).found == [2]


def test_a_negation_without_a_clear_end_gives_no_credit() -> None:
    """The program does not know the verb, so it assumes the worse case."""
    assert read_claims("It needs no paper, and mails reminders.", CLAIMS).found == []


def test_a_negation_between_the_parts_of_a_phrase_denies_it() -> None:
    assert read_claims("Clinics book rooms, but not appointments.", CLAIMS).found == []


def test_words_without_content_and_the_companys_name_are_no_statement() -> None:
    text = "Acme provides a platform that helps teams. Its products support many companies."
    assert read_claims(text, CLAIMS, names=["Acme"]).unexplained == ["many"]


def test_text_without_claims_to_look_for_is_unexplained() -> None:
    reading = read_claims("Acme sells anvils.", [], names=["Acme"])
    assert (reading.found, reading.unexplained) == ([], ["sells anvils"])


def test_empty_text_says_nothing() -> None:
    assert read_claims("", CLAIMS) == read_claims("   ", [])
