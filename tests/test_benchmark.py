"""Tests for the committed benchmark: its gold dataset, saved quotations and report.

If one of them fails after a change of the gold dataset, look the quotations up and run the
evaluation again. Then look at what has changed, and update the numbers in the README:

    python -m app.evaluation.capture
    python -m app.evaluate --metrics evaluation/sample_metrics.json --report evaluation/report.json

Tests that need the evaluated profiles are skipped once a new run has replaced them.
"""

import ast
import re
from pathlib import Path

import pytest

from app.config import PROJECT_ROOT
from app.evaluate import main
from app.evaluation.capture import wanted_pages
from app.evaluation.dataset import (
    EVALUATION_DIR,
    FactCategory,
    GoldDataset,
    VerificationStatus,
    load_dataset,
)
from app.evaluation.normalize import url_key
from app.evaluation.predictions import fingerprint, load_profiles
from app.evaluation.report import EvaluationReport, evaluate
from app.evaluation.scoring import Scores
from app.evaluation.sources import Sources, squeeze, states, unproven_facts
from app.schemas import CompanyProfile

COMPANIES = ["postman.com", "supabase.com", "vapi.ai"]
# The profiles that the counts below are about, and the report as well.
SAMPLE = "df2d04a0679355ccbccede2d45936eb89d5ac10deaec605f57ee0035cc08b259"
# Correct, wrong and missed, counted by hand. Never copy them from a new report: if they
# differ, either the rules of the scoring have changed, or they are broken.
OVERALL = (71, 10, 29)
BY_COMPANY = {"postman.com": (26, 0, 8), "supabase.com": (24, 6, 11), "vapi.ai": (21, 4, 10)}
BY_FIELD = {
    FactCategory.OVERVIEW: (23, 0, 11),
    FactCategory.AUDIENCE: (14, 1, 12),
    FactCategory.EMAIL: (9, 0, 6),
    FactCategory.LEADER: (11, 2, 0),
    FactCategory.TITLE: (11, 2, 0),
    FactCategory.LINKEDIN: (3, 5, 0),
}
MAX_QUOTATION = 250  # Characters. A longer one would be a part of a page, and not a proof.


@pytest.fixture(scope="module")
def dataset() -> GoldDataset:
    return load_dataset(EVALUATION_DIR / "gold_dataset.json")


@pytest.fixture(scope="module")
def profiles() -> dict[str, CompanyProfile]:
    path = PROJECT_ROOT / "output" / "output.json"
    profiles = load_profiles(path) if path.exists() else {}
    if fingerprint(profiles.values()) != SAMPLE:
        pytest.skip("output/output.json is not the sample output of the benchmark")
    return profiles


@pytest.fixture(scope="module")
def sources() -> Sources:
    return Sources.load(EVALUATION_DIR / "sources")


def test_benchmark_covers_every_field_of_every_company(dataset: GoldDataset) -> None:
    assert [company.domain for company in dataset.companies] == COMPANIES
    for domain in COMPANIES:
        facts = dataset.facts_of(domain)
        assert {fact.category for fact in facts} == set(FactCategory)
        verified = {fact.category for fact in facts if fact.is_verified}
        assert verified >= set(FactCategory) - {FactCategory.LINKEDIN}
    assert set(dataset.selection_rules) == set(FactCategory)


def test_committed_files_say_that_nobody_has_audited_the_facts(dataset: GoldDataset) -> None:
    text = (EVALUATION_DIR / "report.json").read_text(encoding="utf-8")
    report = EvaluationReport.model_validate_json(text)
    assert report.benchmark.human_audited is dataset.human_audited is False
    assert "No person has audited" in report.benchmark.method
    assert report.fingerprints.predictions == SAMPLE


def test_scores_are_those_counted_by_hand(
    dataset: GoldDataset, profiles: dict[str, CompanyProfile], sources: Sources
) -> None:
    def counts(scores: Scores) -> tuple[int, int, int]:
        return scores.true_positives, scores.false_positives, scores.false_negatives

    report = evaluate(dataset, profiles, sources)
    assert counts(report.micro) == OVERALL
    assert {item.company: counts(item.scores) for item in report.companies} == BY_COMPANY
    assert {field: counts(scores) for field, scores in report.fields.items()} == BY_FIELD
    assert (report.micro.precision, report.micro.recall, report.micro.f1) == (0.877, 0.71, 0.785)


def test_every_verified_fact_is_proven_by_a_captured_page(
    dataset: GoldDataset, sources: Sources
) -> None:
    assert unproven_facts(dataset, sources) == []


def test_sources_are_among_the_pages_that_were_checked(dataset: GoldDataset) -> None:
    for company in dataset.companies:
        checked = {url_key(str(url)) for url in company.pages_checked}
        cited = {url_key(str(f.source_url)) for f in dataset.facts_of(company.domain) if f.quote}
        assert cited <= checked


def test_every_leader_has_a_title_and_a_statement_about_linkedin(dataset: GoldDataset) -> None:
    for fact in dataset.facts:
        if fact.category is FactCategory.LEADER and fact.status is VerificationStatus.VERIFIED:
            about = {f.category for f in dataset.facts if f.person == fact.value}
            assert about == {FactCategory.TITLE, FactCategory.LINKEDIN}, fact.id


def test_no_page_is_copied(
    dataset: GoldDataset, profiles: dict[str, CompanyProfile], sources: Sources
) -> None:
    """The pages belong to the companies. Only what proves or disproves a fact is saved."""
    wanted = wanted_pages(profiles, dataset)
    pages = {url_key(str(page.url)): page for page in sources.pages()}
    assert set(pages) == set(wanted)
    for key, page in pages.items():
        quotes = {squeeze(quote) for quote in wanted[key].quotes}
        texts = [found.text for found in page.quotations]
        assert {squeeze(text) for text in (*texts, *page.not_found)} <= quotes
        for text in page.mentions:
            assert any(states(text, (), fact) for fact in wanted[key].facts)
        assert all(len(text) <= MAX_QUOTATION for text in (*texts, *page.mentions))
        assert page.looked_for == wanted[key].key, f"{page.url} has to be looked up again"


@pytest.mark.usefixtures("profiles")
def test_committed_files_reproduce_the_committed_report(tmp_path: Path) -> None:
    metrics, path = EVALUATION_DIR / "sample_metrics.json", tmp_path / "report.json"
    assert main(["--metrics", str(metrics), "--report", str(path)]) == 0
    committed = (EVALUATION_DIR / "report.json").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == committed


def test_default_command_leaves_the_committed_report_alone() -> None:
    path = EVALUATION_DIR / "report.json"
    before, changed = path.read_bytes(), path.stat().st_mtime_ns
    try:
        assert main([]) == 0
        assert (path.read_bytes(), path.stat().st_mtime_ns) == (before, changed)
    finally:
        if path.read_bytes() != before:
            path.write_bytes(before)


def test_files_have_no_local_paths() -> None:
    for path in EVALUATION_DIR.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:\\\\|/(home|Users)/|file://", text), path.name


# --- Separation from the extraction ------------------------------------------

SHARED = {"app.config", "app.schemas"}
LOADING = {"app.browser", "app.robots", "app.utils"}  # Only for capturing pages.
EVALUATION_FILES = [*(PROJECT_ROOT / "app" / "evaluation").glob("*.py")]


def imports(path: Path) -> set[str]:
    """Return the project's own modules that a file imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            found |= {node.module or "", *(f"{node.module}.{name.name}" for name in node.names)}
        elif isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
    modules = {".".join(name.split(".")[:3]) for name in found if name.split(".")[0] == "app"}
    return {name for name in modules if _is_module(name)}


def _is_module(name: str) -> bool:
    path = PROJECT_ROOT.joinpath(*name.split("."))
    return path.with_suffix(".py").exists() or (path / "__init__.py").exists() and name != "app"


@pytest.mark.parametrize(
    "path", [*EVALUATION_FILES, PROJECT_ROOT / "app" / "evaluate.py"], ids=lambda path: path.name
)
def test_evaluation_uses_no_rules_of_the_extraction(path: Path) -> None:
    allowed = SHARED | (LOADING if path.name == "capture.py" else set())
    others = {name for name in imports(path) if not name.startswith("app.evaluation")}
    assert others <= allowed


def test_extraction_does_not_know_the_evaluation() -> None:
    for path in (PROJECT_ROOT / "app").glob("*.py"):
        if path.name != "evaluate.py":
            assert not any(name.startswith("app.evaluat") for name in imports(path)), path.name
