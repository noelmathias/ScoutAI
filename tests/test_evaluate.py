"""Tests for the evaluation as a whole: its command line, report and summary."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from app import evaluate as command
from app.evaluation.confidence import CompanyConfidence, assess_confidence
from app.evaluation.matching import MissReason
from app.evaluation.predictions import fingerprint, load_profiles, load_rejected_claims
from app.evaluation.report import NOT_AUDITED, EvaluationReport, evaluate
from app.evaluation.scoring import Counts, Scores
from app.evaluation.sources import CapturedSite
from app.evaluation.summary import render
from tests.evaluation_builders import (
    DOMAIN,
    HOME,
    VERIFIED,
    dataset_payload,
    fact_payload,
    make_dataset,
    make_profile,
    make_sources,
    profile_payload,
)

SECTIONS = ["company_overview", "target_audience", "contact_points", "leadership"]


def two_companies() -> dict[str, Any]:
    """Return a dataset with a second company, about which one fact is known."""
    payload = dataset_payload()
    home = "https://other.com/"
    payload["companies"].append({"domain": "other.com", "name": "Other", "pages_checked": [home]})
    payload["facts"].append(
        fact_payload("target_audience", "Pilots", source_url=home, id="pilots")
        | {"company_domain": "other.com", "status": "verified"}
    )
    return payload


# --- The report --------------------------------------------------------------


def test_perfect_profile_gets_full_marks() -> None:
    report = evaluate(make_dataset(), {DOMAIN: make_profile()}, make_sources(), {DOMAIN: 2})
    assert report.micro == Scores.of(Counts(VERIFIED))
    assert report.macro_by_company.f1 == report.macro_by_field.f1 == 1.0
    assert (report.weak_fields, report.missed_by_reason) == ([], {})
    assert (report.evidence.rejected_claims, report.evidence.unsupported_claim_rate) == (2, 0.0)
    assert report.confidence.companies[0].gap == -0.2
    assert len(report.findings.correct) == VERIFIED
    assert report.findings.rightly_left_out == ["linkedin-profile-john-roe-none"]
    assert report.benchmark.scored_facts == VERIFIED


def test_company_without_a_profile_lowers_the_scores() -> None:
    dataset = make_dataset(**two_companies())
    report = evaluate(dataset, {DOMAIN: make_profile()}, make_sources(), {DOMAIN: 2})
    assert report.micro == Scores.of(Counts(VERIFIED, 0, 1))
    assert report.macro_by_company.recall == 0.5
    assert report.macro_by_company.averaged == {"precision": 1, "recall": 2, "f1": 2}
    missing = report.companies[1]
    assert (missing.company, missing.processing_status, missing.confidence) == (
        "other.com",
        None,
        None,
    )
    assert missing.evidence is None and missing.scores.f1 == 0.0
    assert report.missed_by_reason == {MissReason.NO_PROFILE: 1}
    assert [item.company for item in report.confidence.companies] == [DOMAIN]
    assert "Without a profile, so everything is missed: other.com" in render(report)


def test_no_predictions_at_all() -> None:
    report = evaluate(make_dataset(), {}, make_sources())
    assert report.micro == Scores.of(Counts(0, 0, VERIFIED))
    assert report.evidence.facts == 0 and report.evidence.citation_coverage is None
    assert report.evidence.rejected_claims is None
    assert report.confidence.companies == []
    assert "0 profiles" in report.confidence.note
    assert render(report)


def test_empty_gold_dataset() -> None:
    dataset = make_dataset(facts=[])
    report = evaluate(dataset, {DOMAIN: make_profile()}, make_sources())
    assert (report.micro.precision, report.micro.recall, report.micro.f1) == (None, None, None)
    assert report.findings.not_scored and not report.findings.incorrect
    text = render(report)
    assert "NOT SCORED: " in text and "INCORRECT: 0" in text


def test_failed_extraction_is_not_hidden() -> None:
    profile = make_profile(failed=SECTIONS, visited=[], confidence=0.0)
    report = evaluate(make_dataset(), {DOMAIN: profile}, make_sources(), {DOMAIN: 0})
    assert report.micro == Scores.of(Counts(0, 0, VERIFIED))
    assert report.companies[0].processing_status == "failed"
    assert report.missed_by_reason == {MissReason.FAILED: VERIFIED}
    assert "in sections whose extraction failed" in render(report)


def test_other_companies_are_listed_but_not_evaluated() -> None:
    profiles = {DOMAIN: make_profile(), "other.com": make_profile(domain="other.com")}
    report = evaluate(make_dataset(), profiles, make_sources())
    assert report.companies_not_in_benchmark == ["other.com"]
    assert report.micro == Scores.of(Counts(VERIFIED))
    assert "Not in the benchmark, so not evaluated: other.com" in render(report)


def test_unknown_number_of_rejected_claims_is_not_added_up() -> None:
    dataset = make_dataset(**two_companies())
    other = make_profile(domain="other.com", summary=None, audience=[], emails=[], leaders=[])
    profiles = {DOMAIN: make_profile(), "other.com": other}
    known = evaluate(dataset, profiles, make_sources(), {DOMAIN: 2, "other.com": 3})
    assert known.evidence.rejected_claims == 5
    unknown = evaluate(dataset, profiles, make_sources(), {DOMAIN: 2})
    assert unknown.evidence.rejected_claims is None
    assert [c.evidence and c.evidence.rejected_claims for c in unknown.companies] == [2, None]


def test_counts_add_up_in_every_direction() -> None:
    profile = make_profile(audience=["Airlines"], emails=["sales@acme.com"])
    report = evaluate(make_dataset(**two_companies()), {DOMAIN: profile}, make_sources())
    for name in ("true_positives", "false_positives", "false_negatives"):
        expected = getattr(report.micro, name)
        assert sum(getattr(scores, name) for scores in report.fields.values()) == expected
        assert sum(getattr(item.scores, name) for item in report.companies) == expected
    findings = report.findings
    assert len(findings.correct) == report.micro.true_positives
    assert len(findings.incorrect) == report.micro.false_positives
    assert len(findings.missed) == report.micro.false_negatives == sum(
        report.missed_by_reason.values()
    )
    assert len(findings.correct) + len(findings.missed) == report.benchmark.scored_facts


def test_fingerprint_changes_with_the_content_only() -> None:
    dataset = make_dataset()
    assert fingerprint([dataset]) == fingerprint([make_dataset()])
    assert fingerprint([dataset]) != fingerprint([make_dataset(version="2")])
    assert len(fingerprint([])) == 64


# --- The summary -------------------------------------------------------------


def test_summary_shows_every_kind_of_result() -> None:
    profile = make_profile(
        audience=["small clinics", "Dentists", "Airlines"],
        leaders=[profile_payload()["leadership"]["data"][0] | {"role": "CFO"}],
    )
    report = evaluate(make_dataset(), {DOMAIN: profile}, make_sources())
    text = render(report)
    for expected in (
        "Benchmark test of 2026-01-31: 12 reference facts about 1 companies.",
        "All facts (micro average)",
        "acme.com, target_audience: Airlines (not in the benchmark)",
        "acme.com, leader_title: Jane Doe, CFO (the benchmark says 'CEO')",
        "acme.com, target_audience: Hospitals",
        "acme.com, target_audience: Dentists (an open question in the benchmark)",
        "acme.com, leadership: Jane Doe, CFO: no valid evidence for 'CFO'",
        "Claims rejected before",
        "unknown",
        "not a calibration",
    ):
        assert expected in text
    assert all(len(line) <= 100 for line in text.splitlines())


def test_missing_audit_is_disclosed_until_it_has_been_done() -> None:
    profiles = {DOMAIN: make_profile()}
    report = evaluate(make_dataset(), profiles, make_sources())
    assert not report.benchmark.human_audited and NOT_AUDITED in report.notes
    assert "help of an AI model; not audited by a person" in render(report)
    audited = evaluate(make_dataset(human_audited=True), profiles, make_sources())
    assert audited.benchmark.human_audited and NOT_AUDITED not in audited.notes
    assert "AI model" not in render(audited)


def test_summary_shows_confidence_ranges_only_with_enough_companies() -> None:
    report = evaluate(make_dataset(), {DOMAIN: make_profile()}, make_sources())
    assert "Confidence from" not in render(report)
    companies = [CompanyConfidence.of(DOMAIN, 0.8, Scores.of(Counts(1, 1, 1)))] * 5
    larger = report.model_copy(update={"confidence": assess_confidence(companies)})
    assert "Confidence from 0.8 to 0.9: mean 0.80, mean F1 50.0% (5 profiles)" in render(larger)


# --- The command line --------------------------------------------------------


@pytest.fixture
def files(tmp_path: Path) -> Path:
    """Write valid input files into a folder."""
    site = CapturedSite(company_domain=DOMAIN, pages=make_sources().pages())
    (tmp_path / "sources").mkdir()
    profile = profile_payload()
    profile["confidence_basis"]["validation_pass_rate"] = 0.6
    claims = {"claims": 10, "supported": 6, "rejected": 4, "quotations_verified": 10}
    metrics = {"website_url": HOME, "claims": claims | {"added_by_program": 0}}
    contents: dict[str, Any] = {
        "gold.json": dataset_payload(),
        "output.json": [profile],
        "metrics.json": {"companies": [metrics]},
        "sources/acme.com.json": site.model_dump(mode="json"),
    }
    for name, content in contents.items():
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    return tmp_path


def run(files: Path, *options: str) -> int:
    names = {"gold": "gold.json", "predictions": "output.json", "sources": "sources"}
    arguments = [part for option, name in names.items() for part in (f"--{option}", files / name)]
    return command.main([*map(str, [*arguments, "--report", files / "report.json"]), *options])


def read_report(files: Path) -> EvaluationReport:
    text = (files / "report.json").read_text(encoding="utf-8")
    return EvaluationReport.model_validate_json(text)


def test_evaluation_writes_a_report_and_prints_a_summary(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(files) == 0
    report = read_report(files)
    assert report.micro.f1 == 1.0
    assert report.evidence.rejected_claims is None
    output = capsys.readouterr()
    assert render(report) in output.out
    assert "report.json" in output.out and output.err == ""


def test_rejected_claims_come_from_the_metrics(files: Path) -> None:
    assert run(files, "--metrics", str(files / "metrics.json")) == 0
    assert read_report(files).evidence.rejected_claims == 4


def change_metrics(files: Path, claims: dict[str, Any] | None = None, **fields: Any) -> None:
    metrics = json.loads((files / "metrics.json").read_text(encoding="utf-8")) | fields
    metrics["companies"][0]["claims"] |= claims or {}
    (files / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.mark.parametrize("fields", [{}, {"predictions": None}, {"predictions": ""}])
def test_metrics_without_a_fingerprint_are_marked(
    files: Path, capsys: pytest.CaptureFixture[str], fields: dict[str, Any]
) -> None:
    change_metrics(files, **fields)
    assert not load_rejected_claims(
        files / "metrics.json", load_profiles(files / "output.json")
    ).names_predictions
    assert run(files, "--metrics", str(files / "metrics.json")) == 0
    notes = read_report(files).notes
    assert command.UNPROVEN_METRICS in notes and command.UNVERIFIED_COUNTS not in notes
    assert "The metrics have no fingerprint of the predictions" in capsys.readouterr().out


def test_matching_fingerprint_does_not_vouch_for_the_counts(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profiles = load_profiles(files / "output.json")
    change_metrics(files, predictions=fingerprint(profiles.values()))
    assert run(files, "--metrics", str(files / "metrics.json")) == 0
    notes = read_report(files).notes
    assert command.UNVERIFIED_COUNTS in notes and command.UNPROVEN_METRICS not in notes
    assert "their origin is not verified" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("predictions", ["0" * 64, " "])
def test_metrics_with_another_fingerprint_stop_the_evaluation(
    files: Path, capsys: pytest.CaptureFixture[str], predictions: str
) -> None:
    change_metrics(files, predictions=predictions)
    assert run(files, "--metrics", str(files / "metrics.json")) == 2
    assert "metrics.json belongs to other predictions" in capsys.readouterr().err


def test_metrics_of_another_run_stop_the_evaluation(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    change_metrics(files, {"supported": 5, "rejected": 5})
    assert run(files, "--metrics", str(files / "metrics.json")) == 2
    assert "metrics.json belongs to another run" in capsys.readouterr().err
    assert not (files / "report.json").exists()


SIXTEEN = {"claims": 16, "supported": 14, "rejected": 2, "quotations_verified": 16}


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"rejected": 20}, "acme.com: rejected is 20, but claims is only 16"),  # Times ten.
        ({"quotations_verified": 500}, "quotations_verified is 500, but claims is only 16"),
        ({"quotations_verified": 17}, "quotations_verified is 17, but claims is only 16"),
        ({"supported": 17, "rejected": 0}, "supported is 17, but claims is only 16"),
        ({"rejected": 3}, "supported (14) and rejected (3) do not add up to claims (16)"),
        ({"rejected": -2}, "claims.rejected: Input should be greater than or equal to 0"),
        ({"quotations_verified": -1}, "claims.quotations_verified: Input should be greater"),
        ({"rejected": 2.5}, "claims.rejected: Input should be a valid integer"),
        ({"rejected": 2.0}, "claims.rejected: Input should be a valid integer"),
        ({"rejected": "2"}, "claims.rejected: Input should be a valid integer"),
        ({"quotations_verified": True}, "claims.quotations_verified: Input should be a valid"),
    ],
)
def test_impossible_counts_stop_the_evaluation(
    files: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], problem: str
) -> None:
    profile = profile_payload()
    profile["confidence_basis"]["validation_pass_rate"] = 0.88
    (files / "output.json").write_text(json.dumps([profile]), encoding="utf-8")
    predictions = fingerprint(load_profiles(files / "output.json").values())
    change_metrics(files, SIXTEEN, predictions=predictions)
    assert run(files, "--metrics", str(files / "metrics.json")) == 0
    (files / "report.json").unlink()
    capsys.readouterr()
    change_metrics(files, changes)
    assert run(files, "--metrics", str(files / "metrics.json")) == 2
    output = capsys.readouterr()
    assert problem in output.err and output.out == ""
    assert not (files / "report.json").exists()


def test_without_a_report_argument_nothing_is_written(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {path: path.read_bytes() for path in files.rglob("*") if path.is_file()}
    names = {"gold": "gold.json", "predictions": "output.json", "sources": "sources"}
    arguments = [part for option, name in names.items() for part in (f"--{option}", files / name)]
    assert command.main([*map(str, arguments)]) == 0
    assert {p: p.read_bytes() for p in files.rglob("*") if p.is_file()} == before
    output = capsys.readouterr().out
    assert "All facts (micro average)" in output and "No report was written." in output


def test_same_input_gives_the_same_report_and_changes_nothing_else(files: Path) -> None:
    before = {path: path.read_bytes() for path in files.rglob("*.json")}
    run(files)
    first = (files / "report.json").read_bytes()
    run(files)
    assert (files / "report.json").read_bytes() == first
    assert all(path.read_bytes() == content for path, content in before.items())
    assert files.name.encode() not in first and b"\\\\" not in first  # No local paths.


@pytest.mark.parametrize(
    "name", ["gold.json", "output.json", "metrics.json", "sources/acme.com.json"]
)
@pytest.mark.parametrize("content", [None, "not JSON", '{"unexpected": 1}'])
def test_unusable_input_is_explained(
    files: Path, capsys: pytest.CaptureFixture[str], name: str, content: str | None
) -> None:
    if content is None:
        (files / name).unlink()
    else:
        (files / name).write_text(content, encoding="utf-8")
    assert run(files, "--metrics", str(files / "metrics.json")) == 2
    output = capsys.readouterr()
    assert output.err.startswith("Invalid input: ") and output.out == ""
    assert str(files) not in output.err
    assert not (files / "report.json").exists()


def test_unproven_gold_facts_stop_the_evaluation(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = dataset_payload()
    payload["facts"].append(fact_payload("target_audience", "Pharmacies"))
    (files / "gold.json").write_text(json.dumps(payload), encoding="utf-8")
    assert run(files) == 2
    assert "target-audience-pharmacies: its quotation was not looked up" in capsys.readouterr().err
    assert not (files / "report.json").exists()


def test_report_that_cannot_be_written_is_an_error(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (files / "report.json").mkdir()
    assert run(files) == 2
    assert "The report cannot be written" in capsys.readouterr().err


def test_console_without_unicode_is_no_problem() -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii", newline="")
    command._print("Zoë → CEO", stream)
    stream.flush()
    assert stream.buffer.getvalue() == b"Zo? ? CEO\n"
