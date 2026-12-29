"""What the confidence scores are worth.

The pipeline calculates a confidence score from what it can see itself: how well a
profile is backed by quotations, and how complete it looks. It cannot see what it has
missed. Here, the score stands next to the quality that was measured.

A score is *calibrated* if profiles with a confidence of 0.8 really are about 80 % right.
Finding that out takes many companies, so this module only describes what it finds.
"""

from collections.abc import Sequence
from statistics import fmean
from typing import Self

from pydantic import Field

from app.evaluation.scoring import Scores
from app.schemas import Score, StrictModel

RANGE_STARTS = (0.0, 0.5, 0.7, 0.8, 0.9)
MIN_COMPANIES_PER_RANGE = 5  # The mean of fewer would say more about them than about the score.


class CompanyConfidence(StrictModel):
    """The confidence in a profile, next to its scores."""

    company: str
    confidence: Score
    precision: Score | None
    recall: Score | None
    f1: Score | None
    gap: float | None = Field(description="Confidence minus F1; positive means too confident.")

    @classmethod
    def of(cls, company: str, confidence: float, scores: Scores) -> Self:
        return cls(
            company=company,
            confidence=confidence,
            precision=scores.precision,
            recall=scores.recall,
            f1=scores.f1,
            gap=None if scores.f1 is None else round(confidence - scores.f1, 3),
        )


class ConfidenceRange(StrictModel):
    """The companies whose confidence is in a range."""

    start: float = Field(description="Lowest confidence of the range.")
    end: float = Field(description="Not part of the range, except for 1.0.")
    companies: int
    mean_confidence: Score | None = Field(description="Null if there are too few companies.")
    mean_f1: Score | None = Field(description="Null if there are too few companies.")


class ConfidenceReport(StrictModel):
    companies: list[CompanyConfidence]
    ranges: list[ConfidenceRange]
    note: str


def assess_confidence(companies: Sequence[CompanyConfidence]) -> ConfidenceReport:
    """Group the companies by confidence, and say how little can be concluded."""
    ends = (*RANGE_STARTS[1:], 1.0)
    return ConfidenceReport(
        companies=list(companies),
        ranges=[
            _range(start, end, companies) for start, end in zip(RANGE_STARTS, ends, strict=True)
        ],
        note=(
            f"Sample size: {len(companies)} profiles. This is a description, and not a "
            "calibration: it cannot show how reliable the confidence scores are in general. "
            f"Means are only given for ranges with at least {MIN_COMPANIES_PER_RANGE} profiles."
        ),
    )


def _range(start: float, end: float, companies: Sequence[CompanyConfidence]) -> ConfidenceRange:
    inside = [
        (company.confidence, company.f1)
        for company in companies
        if company.f1 is not None
        and (start <= company.confidence < end or company.confidence == end == 1)
    ]
    confidences, scores = zip(*inside, strict=True) if inside else ((), ())
    enough = len(inside) >= MIN_COMPANIES_PER_RANGE
    return ConfidenceRange(
        start=start,
        end=end,
        companies=len(inside),
        mean_confidence=round(fmean(confidences), 3) if enough else None,
        mean_f1=round(fmean(scores), 3) if enough else None,
    )
