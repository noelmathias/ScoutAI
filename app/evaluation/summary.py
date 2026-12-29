"""The evaluation report as text for the terminal."""

import textwrap
from collections.abc import Iterable, Sequence
from itertools import groupby

from app.evaluation.dataset import FactCategory
from app.evaluation.evidence import EvidenceMetrics
from app.evaluation.matching import MissedFact, MissReason, Statement
from app.evaluation.report import EvaluationReport
from app.evaluation.scoring import MacroScores, Scores

WIDTH = 100
_REASONS = {
    MissReason.NO_PROFILE: "without a profile of the company",
    MissReason.FAILED: "in sections whose extraction failed",
    MissReason.OTHER_VALUE: "with another value in the profile",
    MissReason.OVERLOOKED: "whose source page the crawl did visit",
    MissReason.NAMED_ELSEWHERE: "named on another visited page, for example in its menu",
    MissReason.PAGE_NOT_VISITED: "on pages that the crawl did not visit",
}
_SCORE_COLUMNS = ("correct", "wrong", "missed", "precision", "recall", "F1")

Row = Sequence[str]


def render(report: EvaluationReport) -> str:
    """Return the whole summary."""
    sections = [
        _introduction(report),
        _scores(report),
        _found(report),
        _evidence(report),
        _confidence(report),
        _incorrect(report),
        _missed(report),
        *([_not_scored(report)] if report.findings.not_scored else []),
        "\n".join(_wrap(note, "Note: ") for note in report.notes),
    ]
    return "\n\n".join(sections)


def _introduction(report: EvaluationReport) -> str:
    benchmark = report.benchmark
    lines = [
        f"Benchmark {benchmark.version} of {benchmark.captured_on}: "
        f"{benchmark.scored_facts} reference facts about {benchmark.companies} companies.",
        "A person has audited the reference facts."
        if benchmark.human_audited
        else "Selected and checked with the help of an AI model; not audited by a person.",
        f"Not scored: {benchmark.pending_facts} open questions and "
        f"{benchmark.unavailable_facts} facts not found on the pages checked.",
    ]
    without = [item.company for item in report.companies if item.processing_status is None]
    if without:
        lines.append(f"Without a profile, so everything is missed: {', '.join(without)}")
    if report.companies_not_in_benchmark:
        others = ", ".join(report.companies_not_in_benchmark)
        lines.append(f"Not in the benchmark, so not evaluated: {others}")
    return "\n".join(lines)


def _scores(report: EvaluationReport) -> str:
    rows = [
        ("All facts (micro average)", *_score_cells(report.micro)),
        (f"Mean of {len(report.companies)} companies", *_macro_cells(report.macro_by_company)),
        (f"Mean of {len(report.fields)} fields", *_macro_cells(report.macro_by_field)),
        (),
        *((item.company, *_score_cells(item.scores)) for item in report.companies),
        (),
        *((field, *_score_cells(scores)) for field, scores in report.fields.items()),
    ]
    return _table(("SCORES", *_SCORE_COLUMNS), rows)


def _found(report: EvaluationReport) -> str:
    """Show where the companies differ, and name the weak fields."""

    def cell(scores: Scores) -> str:
        known = scores.true_positives + scores.false_negatives
        return f"{scores.true_positives} of {known}" if known else "-"

    header = ("FACTS FOUND", *(item.company for item in report.companies))
    rows = [
        (field, *(cell(item.fields[field]) for item in report.companies))
        for field in FactCategory
    ]
    weak = [
        _wrap(", ".join(fields) or "none", f"  {name}: ")
        for name, fields in (
            ("all companies", report.weak_fields),
            *((item.company, item.weak_fields) for item in report.companies),
        )
    ]
    title = "Weak fields, whose F1 is below that of all fields together:"
    return "\n".join([_table(header, rows), "", title, *weak])


def _evidence(report: EvaluationReport) -> str:
    measured = [item for item in report.companies if item.evidence]
    columns = [*(item.evidence for item in measured if item.evidence), report.evidence]

    def row(name: str, part: str, whole: str, rate: str) -> Row:
        def cell(metrics: EvidenceMetrics) -> str:
            share = _percent(getattr(metrics, rate))
            return f"{getattr(metrics, part)} of {getattr(metrics, whole)} ({share})"

        return name, *map(cell, columns)

    def rejected(metrics: EvidenceMetrics) -> str:
        return "unknown" if metrics.rejected_claims is None else str(metrics.rejected_claims)

    rows = [
        row("Facts with a citation", "facts_cited", "facts", "citation_coverage"),
        row("Exact quotations", "quotations_exact", "quotations", "quotation_validity"),
        row("Valid source addresses", "source_urls_valid", "quotations", "source_url_validity"),
        ("Unsupported facts", *(_unsupported(metrics) for metrics in columns)),
        ("Claims rejected before", *map(rejected, columns)),
    ]
    table = _table(("EVIDENCE", *(item.company for item in measured), "all"), rows)
    problems = [
        _wrap(f"{item.value}: {item.problem}", f"  {item.company}, {item.section}: ")
        for item in report.findings.evidence_problems
    ]
    return "\n".join([table, *(["", "Problems with evidence:", *problems] if problems else [])])


def _unsupported(metrics: EvidenceMetrics) -> str:
    unsupported = metrics.facts - metrics.facts_supported
    return f"{unsupported} of {metrics.facts} ({_percent(metrics.unsupported_claim_rate)})"


def _confidence(report: EvaluationReport) -> str:
    confidence = report.confidence
    rows = [
        (
            item.company,
            f"{item.confidence:.2f}",
            _percent(item.precision),
            _percent(item.recall),
            _percent(item.f1),
            "-" if item.gap is None else f"{item.gap:+.2f}",
        )
        for item in confidence.companies
    ]
    lines = [_table(("CONFIDENCE", "score", "precision", "recall", "F1", "score - F1"), rows)]
    lines += [
        f"Confidence from {item.start:.1f} to {item.end:.1f}: mean {item.mean_confidence:.2f}, "
        f"mean F1 {_percent(item.mean_f1)} ({item.companies} profiles)"
        for item in confidence.ranges
        if item.mean_confidence is not None
    ]
    return "\n".join([*lines, _wrap(confidence.note)])


def _incorrect(report: EvaluationReport) -> str:
    return _list_statements("INCORRECT", report.findings.incorrect)


def _not_scored(report: EvaluationReport) -> str:
    return _list_statements("NOT SCORED", report.findings.not_scored)


def _list_statements(title: str, statements: Sequence[Statement]) -> str:
    lines = [f"{title}: {len(statements)}"]
    lines += [
        _wrap(f"{_name(item)} ({item.reason})", f"  {item.company}, {item.field}: ")
        for item in statements
    ]
    return "\n".join(lines)


def _missed(report: EvaluationReport) -> str:
    missed = report.findings.missed
    lines = [f"MISSED FACTS: {len(missed)}"]
    lines += [f"  {count} {_REASONS[why]}" for why, count in report.missed_by_reason.items()]
    for (company, field), facts in groupby(missed, key=lambda fact: (fact.company, fact.field)):
        lines.append(_wrap("; ".join(map(_name, facts)), f"  {company}, {field}: "))
    return "\n".join(lines)


def _name(item: Statement | MissedFact) -> str:
    return f"{item.person}, {item.value}" if item.person else item.value


def _score_cells(scores: Scores) -> Row:
    counts = (scores.true_positives, scores.false_positives, scores.false_negatives)
    return *map(str, counts), *map(_percent, (scores.precision, scores.recall, scores.f1))


def _macro_cells(scores: MacroScores) -> Row:
    return "", "", "", *map(_percent, (scores.precision, scores.recall, scores.f1))


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _table(header: Row, rows: Iterable[Row]) -> str:
    """Align the first column to the left and the others to the right."""
    lines = [header, *rows]
    widths = [max(len(line[i]) for line in lines if line) for i in range(len(header))]
    return "\n".join(
        "  ".join(
            cell.rjust(width) if index else cell.ljust(width)
            for index, (cell, width) in enumerate(zip(line, widths, strict=False))
        ).rstrip()
        for line in lines
    )


def _wrap(text: str, start: str = "") -> str:
    return textwrap.fill(
        text, WIDTH, initial_indent=start, subsequent_indent="    " if start else ""
    )
