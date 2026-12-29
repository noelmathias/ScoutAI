"""Tests for tracing the facts of a profile, and the gold facts, to official pages."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.dataset import BenchmarkError
from app.evaluation.evidence import EvidenceCounts, EvidenceProblem, check_evidence
from app.evaluation.sources import (
    CapturedPage,
    CapturedSite,
    QuoteStatus,
    Sources,
    contains_address,
    find_quotation,
    unproven_facts,
)
from app.schemas import AudienceSegment, CompanyProfile, Evidence, TeamMember
from tests.evaluation_builders import (
    AUDIENCE_QUOTE,
    DOMAIN,
    HOME,
    HOME_QUOTE,
    JANE,
    PAGES,
    PRESS,
    SUMMARY,
    TEAM,
    captured_page,
    cite,
    dataset_payload,
    fact_payload,
    make_dataset,
    make_profile,
    make_sources,
    person,
)

NOT_ON_PAGE = "the quotation is not on the cited page"
NOT_LOOKED_UP = "not looked up yet; run python -m app.evaluation.capture"
OFF_SITE = "the source is not on the company's website"
NOT_LOADED = "the source was not loaded in the crawl"


def check(
    profile: CompanyProfile, sources: Sources | None = None
) -> tuple[EvidenceCounts, list[EvidenceProblem]]:
    dataset = make_dataset()
    return check_evidence(
        profile, dataset.companies[0], dataset.facts, sources or make_sources()
    )


def with_segment(segment: str, *evidence: dict[str, str]) -> CompanyProfile:
    """Return a profile that consists of one segment, whatever its evidence is.

    The output schema refuses some evidence, but the evaluation has to notice it as well.
    """
    profile = make_profile(summary=None, emails=[], leaders=[], audience=["Hospitals"])
    citations = [Evidence.model_validate(item) for item in evidence]
    fact = AudienceSegment(segment=segment, evidence=citations)
    section = profile.target_audience.model_copy(update={"data": [fact]})
    return profile.model_copy(update={"target_audience": section})


def searched_in_vain(*quotes: str) -> Sources:
    """Return sources in which some quotations are known not to be on the homepage."""
    home = captured_page(HOME, *PAGES[HOME], not_found=list(quotes))
    return make_sources(home, captured_page(PRESS, AUDIENCE_QUOTE))


# --- Profiles ----------------------------------------------------------------


def test_perfect_profile_is_fully_supported() -> None:
    counts, problems = check(make_profile())
    assert problems == []
    assert counts == EvidenceCounts(
        facts=7,
        facts_cited=7,
        facts_supported=7,
        quotations=7,
        quotations_exact=7,
        source_urls_valid=7,
    )
    metrics = counts.metrics(rejected_claims=3)
    assert metrics.citation_coverage == metrics.quotation_validity == 1.0
    assert (metrics.unsupported_claim_rate, metrics.rejected_claims) == (0.0, 3)


@pytest.mark.parametrize(
    ("evidence", "problem", "exact", "valid_urls"),
    [
        (cite("Hospitals love Acme"), NOT_ON_PAGE, 0, 1),  # Invented.
        (cite("made for small clinics and Hospitals"), NOT_ON_PAGE, 0, 1),  # Another case.
        (cite("Made for hospitals"), NOT_ON_PAGE, 0, 1),  # Words left out.
        (cite("Jane Doe, CEO"), NOT_ON_PAGE, 0, 1),  # On another page.
        (cite(AUDIENCE_QUOTE, "https://acme.com.example.org/"), OFF_SITE, 0, 0),
        (cite(AUDIENCE_QUOTE, "https://example.org/"), OFF_SITE, 0, 0),
        (cite(AUDIENCE_QUOTE, PRESS), NOT_LOADED, 1, 0),  # It is there, but how is it known?
    ],
)
def test_invalid_citation_gives_no_support(
    evidence: list[dict[str, str]], problem: str, exact: int, valid_urls: int
) -> None:
    sources = searched_in_vain(evidence[0]["quote"])
    counts, problems = check(with_segment("Hospitals", *evidence), sources)
    assert (counts.facts, counts.facts_cited, counts.facts_supported) == (1, 1, 0)
    assert (counts.quotations, counts.quotations_exact) == (1, exact)
    assert counts.source_urls_valid == valid_urls
    assert [(item.company, item.section, item.value, item.problem) for item in problems] == [
        (DOMAIN, "target_audience", "Hospitals", problem)
    ]
    assert problems[0].source_url == evidence[0]["source_url"]
    assert counts.metrics(None).unsupported_claim_rate == 1.0


def test_one_valid_citation_is_enough_but_the_other_is_reported() -> None:
    evidence = [*cite(AUDIENCE_QUOTE), *cite("Hospitals love Acme")]
    sources = searched_in_vain("Hospitals love Acme")
    counts, problems = check(with_segment("Hospitals", *evidence), sources)
    assert (counts.facts_supported, counts.quotations, counts.quotations_exact) == (1, 2, 1)
    assert [item.problem for item in problems] == [NOT_ON_PAGE]
    assert counts.metrics(None).quotation_validity == 0.5


def test_fact_without_evidence_is_not_supported() -> None:
    counts, problems = check(with_segment("Hospitals"))
    metrics = counts.metrics(None)
    assert (metrics.citation_coverage, metrics.unsupported_claim_rate) == (0.0, 1.0)
    assert metrics.quotation_validity is metrics.source_url_validity is None
    assert [item.problem for item in problems] == ["it has no evidence"]


def test_genuine_quotation_has_to_contain_the_fact() -> None:
    counts, problems = check(with_segment("Airlines", *cite(AUDIENCE_QUOTE)))
    assert (counts.quotations_exact, counts.facts_supported) == (1, 0)
    assert [item.problem for item in problems] == ["no valid evidence for 'Airlines'"]


@pytest.mark.parametrize("pages", [[], [captured_page(TEAM, "Jane Doe, CEO")]])
def test_quotation_that_was_not_looked_up_is_no_support(pages: list[CapturedPage]) -> None:
    profile = with_segment("Hospitals", *cite("Hospitals", TEAM))
    counts, problems = check(profile, Sources(pages))
    assert (counts.quotations_not_checked, counts.quotations_not_found) == (1, 0)
    assert (counts.source_urls_valid, counts.facts_supported) == (1, 0)
    assert [item.problem for item in problems] == [NOT_LOOKED_UP]


def with_leader(leader: dict[str, Any]) -> CompanyProfile:
    return make_profile(summary=None, audience=[], emails=[], leaders=[leader])


@pytest.mark.parametrize(
    ("leader", "missing"),
    [
        (person("Jane Doe", "CEO") | {"role": "Founder"}, "'Founder'"),
        (person("Jane Doe", "CEO") | {"name": "Janet Doe"}, "'Janet Doe'"),
        (person("Jane Doe", "CEO", JANE + "2"), f"'{JANE}2'"),  # Linked nowhere.
    ],
)
def test_every_detail_of_a_leader_needs_evidence(leader: dict[str, Any], missing: str) -> None:
    counts, problems = check(with_leader(leader))
    assert (counts.quotations_exact, counts.facts_supported) == (1, 0)
    assert [item.problem for item in problems] == [f"no valid evidence for {missing}"]


def test_linkedin_profile_may_be_linked_on_another_loaded_page() -> None:
    page = captured_page(HOME, "Our CEO, Jane Doe")
    leader = person("Jane Doe", "CEO", JANE) | {"evidence": cite("Our CEO, Jane Doe")}
    assert check(with_leader(leader), make_sources(page))[0].facts_supported == 1
    unvisited = make_profile(
        summary=None, audience=[], emails=[], leaders=[leader], visited=[HOME]
    )
    assert check(unvisited, make_sources(page))[0].facts_supported == 0


def test_name_and_title_may_stand_in_different_quotations() -> None:
    leader = TeamMember(
        name="Jane Doe",
        role="CEO",
        evidence=[*cite("Jane Doe", TEAM), *cite("CEO", TEAM)],
    )
    profile = with_leader(leader.model_dump(mode="json"))
    assert check(profile)[0].facts_supported == 1


@pytest.mark.parametrize(
    ("summary", "problem"),
    [
        (f"{SUMMARY[:-1]} and pet insurance.", "no valid evidence for 'pet insurance'"),
        ("Acme is a scheduling platform. It sells anvils.", "no valid evidence for 'sells anvils'"),
    ],
)
def test_every_claim_of_an_overview_has_to_be_quoted(summary: str, problem: str) -> None:
    counts, problems = check(make_profile(summary=summary))
    assert (counts.facts, counts.facts_supported) == (7, 6)
    assert [(item.section, item.problem) for item in problems] == [("company_overview", problem)]


def test_verified_claim_is_not_supported_if_its_quotation_is_about_something_else() -> None:
    payload = make_profile().model_dump(mode="json")
    payload["company_overview"]["data"]["evidence"] = cite(AUDIENCE_QUOTE)
    counts, problems = check(CompanyProfile.model_validate(payload))
    assert counts.facts_supported == 6
    assert "'Acme books appointments', 'Acme sends reminders'" in problems[0].problem


def test_counts_of_companies_are_added() -> None:
    one = EvidenceCounts(1, 2, 3, 4, 5, 6, 7, 8)
    two = EvidenceCounts(10, 20, 30, 40, 50, 60, 70, 80)
    assert one + two == EvidenceCounts(11, 22, 33, 44, 55, 66, 77, 88)
    assert EvidenceCounts().metrics(None).model_dump(exclude_none=True) == dict.fromkeys(
        EvidenceCounts.__slots__, 0
    )


# --- Quotations that were looked up ------------------------------------------


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("Write to sales@acme.com", QuoteStatus.EXACT),
        ("Write  to\nsales@acme.com", QuoteStatus.EXACT),
        ("Writeto sales@acme.com", QuoteStatus.EXACT),  # HTML does not say where spaces are.
        ("Write\u200b to sales@acme.com", QuoteStatus.EXACT),
        ("to sales@acme.com", QuoteStatus.EXACT),  # A part of what was found.
        ("write to sales@acme.com", QuoteStatus.NOT_CHECKED),
        ("Write to sales@acme.com!", QuoteStatus.NOT_CHECKED),
        ("small clinics and hospitals Write to", QuoteStatus.NOT_CHECKED),  # Out of two.
        (" ", QuoteStatus.NOT_CHECKED),
    ],
)
def test_only_white_space_is_ignored_in_quotations(quote: str, expected: QuoteStatus) -> None:
    assert make_sources().quote_status(HOME, quote) is expected


@pytest.mark.parametrize(
    ("quote", "text"),
    [
        ("jp@acme.com", "info-jp@acme.com"),
        ("sales@acme.com", "Write to pre.sales@acme.com"),
        ("me@acme.com", "me+you@acme.com or some@acme.com"),
        ("you@acme.com", "me+you@acme.com"),
        ("sales@acme.com", "sales@acme.com.au"),
        ("sales@acme", "sales@acme.com"),
        ("@acme.com", "sales@acme.com"),
        ("acme.com", "docs.acme.com"),
        ("acme.com", "acme.com/pricing"),
        ("acme.com/pri", "https://acme.com/pricing"),
        ("janedoe", "https://www.linkedin.com/in/janedoe-2"),
        ("cme is a tool", "Acme is a tool"),
        ("Acme is a too", "Acme is a tool"),
        ("Acme is AI", "Acme is AI-native"),
        ("Founder", "Co-Founder"),
        ("founder", "co\u2011founder"),
        ("API", "API_KEY"),
        ("500 companies", "2,500 companies"),
        ("Q", "Q&A"),
        ("don", "don't stop"),
        ("C", "C++ developers"),
        ("", "Acme"),
    ],
)
def test_fragments_are_no_quotations(quote: str, text: str) -> None:
    assert find_quotation(quote, text) is None


@pytest.mark.parametrize(
    ("quote", "text"),
    [
        ("info-jp@acme.com", "Japan: info-jp@acme.com."),
        ("sales@acme.com", "<sales@acme.com>, (sales@acme.com)"),
        ("sales@acme.com", "mailto:sales@acme.com"),
        ("jp@acme.com", "info-jp@acme.com or jp@acme.com"),  # The second one is whole.
        ("acme.com", "Visit acme.com."),
        ("https://acme.com/a", "See https://acme.com/a."),
        ("Jane Doe, CTO", "Jane Doe, CTO/Co-Founder"),
        ("create better APIs", "so you can create better APIs\u2014faster."),
        ("Acme", "Acme's CEO"),
        ("Acme", "\u201cAcme\u201d"),
        ("faster", "(better, faster, stronger)"),
        ("Jane Doe CEO", "Jane Doe\nCEO"),
        ("Jane DoeCEO", "Jane  Doe \u200b CEO"),
        ("500,000 companies", "Used by 500,000 companies!"),
        ("Acme Inc.", "Acme Inc. sells anvils"),
        ("C++", "C++ developers"),
    ],
)
def test_punctuation_and_white_space_do_not_harm_a_quotation(quote: str, text: str) -> None:
    assert find_quotation(quote, text) is not None


def test_piece_of_an_address_does_not_support_an_invented_one() -> None:
    home = captured_page(HOME, "Write to info-jp@acme.com")
    profile = make_profile(summary=None, audience=[], leaders=[], emails=["jp@acme.com"])
    counts, problems = check(profile, make_sources(home))
    assert (counts.quotations_exact, counts.facts_supported) == (0, 0)
    assert [item.value for item in problems] == ["jp@acme.com"]


def test_only_a_search_can_disprove_a_quotation() -> None:
    sources = searched_in_vain("Acme sells anvils")
    assert sources.quote_status(HOME, "Acme sells anvils") is QuoteStatus.NOT_FOUND
    assert sources.quote_status(HOME, "Acme  sells\nanvils") is QuoteStatus.NOT_FOUND
    assert sources.quote_status(HOME, "Acme sells") is QuoteStatus.NOT_CHECKED  # It may be there.
    assert sources.quote_status(TEAM, "Acme sells anvils") is QuoteStatus.NOT_CHECKED
    assert sources.quote_status("https://acme.com/new", "Text") is QuoteStatus.NOT_CHECKED


def test_page_is_found_by_every_spelling_of_its_address() -> None:
    assert make_sources().quote_status("http://www.acme.com", HOME_QUOTE) is QuoteStatus.EXACT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Write to sales@acme.com.", True),
        ("mailto:Sales@acme.com?subject=Hello", True),
        ("(sales@acme.com)", True),
        ("presales@acme.com", False),
        ("pre.sales@acme.com", False),
        ("sales@acme.com.au", False),
        ("sales@acme.company", False),
        ("sales at acme.com", False),
    ],
)
def test_only_whole_addresses_count(text: str, expected: bool) -> None:
    assert contains_address(text, "sales@acme.com") is expected


def test_captured_pages_are_loaded_from_all_files(tmp_path: Path) -> None:
    for name, url in (("a", HOME), ("b", "https://other.com/")):
        site = CapturedSite(company_domain=f"{name}.com", pages=[captured_page(url, "Text")])
        (tmp_path / f"{name}.json").write_text(site.model_dump_json(), encoding="utf-8")
    sources = Sources.load(tmp_path)
    assert [str(page.url) for page in sources.pages()] == [HOME, "https://other.com/"]
    assert sources.page("https://other.com") and not sources.page(TEAM)


@pytest.mark.parametrize("content", [None, "{", json.dumps({"company_domain": "acme.com"})])
def test_missing_or_invalid_captured_pages_are_refused(
    tmp_path: Path, content: str | None
) -> None:
    if content:
        (tmp_path / "acme.com.json").write_text(content, encoding="utf-8")
    with pytest.raises(BenchmarkError):
        Sources.load(tmp_path)


# --- Gold facts --------------------------------------------------------------


def test_gold_facts_of_the_builders_are_proven() -> None:
    assert unproven_facts(make_dataset(), make_sources()) == []


@pytest.mark.parametrize(
    ("fact", "problem"),
    [
        (
            fact_payload("target_audience", "Pharmacies", quote="For pharmacies"),
            "its quotation is not on the page",
        ),
        (
            fact_payload("target_audience", "Pharmacies", quote="Pharmacies"),
            "its quotation was not looked up yet",
        ),
        (
            fact_payload("target_audience", "Pharmacies", quote=HOME_QUOTE),
            "does not contain the fact",
        ),
        (
            fact_payload("target_audience", "Pharmacies", source_url="https://acme.com/new"),
            "its quotation was not looked up yet",
        ),
        (
            fact_payload("contact_email", "info@acme.com", quote="Write to sales@acme.com"),
            "does not contain the fact",
        ),
        (
            fact_payload(
                "leader_title", "CTO", person="Jane Doe", quote="Jane Doe, CEO", source_url=TEAM
            ),
            "does not contain the fact",
        ),
        (
            fact_payload(
                "leader_title", "CEO", person="John Roe", quote="CEO", source_url=TEAM
            ),
            "does not contain the fact",  # It does not say whose title it is.
        ),
        (
            fact_payload("linkedin_profile", JANE, person="Jane Doe", quote="Made for"),
            "does not contain the fact",  # Not linked on this page.
        ),
    ],
)
def test_unproven_gold_fact_is_reported(fact: dict[str, Any], problem: str) -> None:
    people = [other for other in dataset_payload()["facts"] if other["category"] == "leader_name"]
    dataset = make_dataset(facts=[*people, fact])
    problems = unproven_facts(dataset, searched_in_vain("For pharmacies"))
    assert len(problems) == 1
    assert problems[0].startswith(f"{fact['id']}: ") and problem in problems[0]


def test_gold_address_may_be_the_target_of_a_link() -> None:
    link = {"text": "here", "url": "mailto:info@acme.com"}
    page = captured_page(PRESS, "Write to us here", links=[link])
    fact = fact_payload("contact_email", "info@acme.com", quote="us here", source_url=PRESS)
    dataset = make_dataset(facts=[fact])
    assert unproven_facts(dataset, Sources([page])) == []
    unlinked: CapturedPage = page.model_copy(update={"links": []})
    assert len(unproven_facts(dataset, Sources([unlinked]))) == 1


def test_only_verified_facts_need_proof() -> None:
    facts = [
        fact_payload("target_audience", "Airlines", status="pending", quote=None),
        fact_payload("contact_email", None, status="unavailable", quote=None),
    ]
    assert unproven_facts(make_dataset(facts=facts), Sources()) == []
