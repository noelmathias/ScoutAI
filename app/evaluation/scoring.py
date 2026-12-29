"""Precision, recall and F1.

* Precision: which share of the scored statements is correct? TP / (TP + FP)
* Recall: which share of the verified facts was found? TP / (TP + FN)
* F1: the harmonic mean of the two. 2 TP / (2 TP + FP + FN)

A value that would be a division by zero is ``None``, not 0 or 1: nothing was measured.

A *micro* average adds up all counts first, so every fact has the same weight. A *macro*
average is the plain mean of finished scores, so every company, or every field, has the
same weight, however few facts it has.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Self

from pydantic import Field

from app.evaluation.dataset import FactCategory
from app.evaluation.matching import CompanyMatch, Verdict
from app.schemas import Score, StrictModel


@dataclass(frozen=True, slots=True)
class Counts:
    """Outcomes that were counted. Adding them gives the micro average."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    def __add__(self, other: Self) -> "Counts":
        return Counts(
            self.true_positives + other.true_positives,
            self.false_positives + other.false_positives,
            self.false_negatives + other.false_negatives,
        )

    @property
    def precision(self) -> float | None:
        return _divide(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> float | None:
        return _divide(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def f1(self) -> float | None:
        correct = 2 * self.true_positives
        return _divide(correct, correct + self.false_positives + self.false_negatives)


class Scores(StrictModel):
    """Counts with the scores that follow from them."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: Score | None = Field(description="Null if nothing was predicted and scored.")
    recall: Score | None = Field(description="Null without verified facts.")
    f1: Score | None

    @classmethod
    def of(cls, counts: Counts) -> Self:
        return cls(
            true_positives=counts.true_positives,
            false_positives=counts.false_positives,
            false_negatives=counts.false_negatives,
            precision=_rounded(counts.precision),
            recall=_rounded(counts.recall),
            f1=_rounded(counts.f1),
        )


class MacroScores(StrictModel):
    """Means of scores. Scores that are null are left out, and not counted as 0."""

    precision: Score | None
    recall: Score | None
    f1: Score | None
    averaged: dict[str, int] = Field(description="How many scores each mean is made of.")

    @classmethod
    def of(cls, groups: Iterable[Counts]) -> Self:
        groups = list(groups)
        defined = {
            name: [score for group in groups if (score := getattr(group, name)) is not None]
            for name in ("precision", "recall", "f1")
        }
        means = {name: _divide(sum(scores), len(scores)) for name, scores in defined.items()}
        return cls(
            **{name: _rounded(mean) for name, mean in means.items()},
            averaged={name: len(scores) for name, scores in defined.items()},
        )


FieldCounts = Mapping[FactCategory, Counts]


def count_fields(match: CompanyMatch) -> dict[FactCategory, Counts]:
    """Count the outcomes of every field of a company."""
    verdicts = Counter((statement.field, statement.verdict) for statement in match.statements)
    missed = Counter(fact.field for fact in match.missed)
    return {
        field: Counts(
            true_positives=verdicts[field, Verdict.CORRECT],
            false_positives=verdicts[field, Verdict.INCORRECT],
            false_negatives=missed[field],
        )
        for field in FactCategory
    }


def total(counts: Iterable[Counts]) -> Counts:
    return sum(counts, Counts())


def total_fields(companies: Iterable[FieldCounts]) -> dict[FactCategory, Counts]:
    """Add up the companies, but keep the fields apart."""
    companies = list(companies)
    return {field: total(fields[field] for fields in companies) for field in FactCategory}


def weak_fields(fields: FieldCounts) -> list[FactCategory]:
    """Return the fields with a lower F1 than all fields together, the weakest first."""
    overall = total(fields.values()).f1
    scores = {field: counts.f1 for field, counts in fields.items()}
    weak = [
        (score, field)
        for field, score in scores.items()
        if score is not None and overall is not None and score < overall
    ]
    return [field for _, field in sorted(weak, key=lambda item: item[0])]


def _divide(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _rounded(value: float | None) -> float | None:
    """Keep three digits, which is one decimal place of a percentage."""
    return None if value is None else round(value, 3)
