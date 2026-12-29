"""Tests for precision, recall, F1, their averages, and the comparison with confidence."""

import pytest

from app.evaluation.confidence import (
    MIN_COMPANIES_PER_RANGE,
    CompanyConfidence,
    assess_confidence,
)
from app.evaluation.dataset import FactCategory
from app.evaluation.scoring import (
    Counts,
    MacroScores,
    Scores,
    total,
    total_fields,
    weak_fields,
)

# --- Precision, recall and F1 ------------------------------------------------


@pytest.mark.parametrize(
    ("counts", "precision", "recall", "f1"),
    [
        (Counts(8, 2, 0), 0.8, 1.0, 16 / 18),
        (Counts(6, 2, 4), 0.75, 0.6, 12 / 18),
        (Counts(1, 0, 3), 1.0, 0.25, 0.4),
        (Counts(5, 0, 0), 1.0, 1.0, 1.0),
        (Counts(0, 3, 2), 0.0, 0.0, 0.0),
        (Counts(0, 0, 4), None, 0.0, 0.0),  # Nothing predicted: no precision.
        (Counts(0, 4, 0), 0.0, None, 0.0),  # Nothing to find: no recall.
        (Counts(0, 0, 0), None, None, None),
    ],
)
def test_scores_follow_from_the_counts(
    counts: Counts, precision: float | None, recall: float | None, f1: float | None
) -> None:
    assert counts.precision == precision
    assert counts.recall == recall
    assert counts.f1 == (None if f1 is None else pytest.approx(f1))


@pytest.mark.parametrize("counts", [Counts(7, 3, 5), Counts(2, 9, 1), Counts(30, 1, 40)])
def test_f1_is_the_harmonic_mean(counts: Counts) -> None:
    assert counts.precision and counts.recall
    mean = 2 * counts.precision * counts.recall / (counts.precision + counts.recall)
    assert counts.f1 == pytest.approx(mean)


def test_scores_are_rounded_only_once() -> None:
    scores = Scores.of(Counts(23, 0, 11))
    assert scores.recall == 0.676  # 0.67647: four digits first would give 0.677 later.
    assert (scores.true_positives, scores.false_positives, scores.false_negatives) == (23, 0, 11)


# --- Averages ----------------------------------------------------------------

LARGE, SMALL = Counts(90, 10, 0), Counts(1, 1, 8)


def test_micro_average_gives_every_fact_the_same_weight() -> None:
    micro = Scores.of(total([LARGE, SMALL]))
    assert micro.true_positives == 91
    assert micro.precision == round(91 / 102, 3)
    assert micro.recall == round(91 / 99, 3)
    assert micro.f1 == round(182 / 201, 3)


def test_macro_average_gives_every_group_the_same_weight() -> None:
    macro = MacroScores.of([LARGE, SMALL])
    assert macro.precision == round((0.9 + 0.5) / 2, 3)
    assert macro.recall == round((1 + 1 / 9) / 2, 3)
    assert macro.f1 == round((180 / 190 + 2 / 11) / 2, 3)
    assert macro.averaged == {"precision": 2, "recall": 2, "f1": 2}


def test_both_averages_agree_if_all_groups_are_alike() -> None:
    groups = [Counts(3, 1, 2)] * 4
    micro, macro = Scores.of(total(groups)), MacroScores.of(groups)
    assert (micro.precision, micro.recall, micro.f1) == (macro.precision, macro.recall, macro.f1)


def test_macro_average_leaves_out_what_was_not_measured() -> None:
    macro = MacroScores.of([Counts(1, 1, 0), Counts(0, 0, 2), Counts()])
    assert macro.precision == 0.5  # Only the first group has predictions.
    assert macro.recall == 0.5
    assert macro.averaged == {"precision": 1, "recall": 2, "f1": 2}


def test_averages_of_nothing_are_undefined() -> None:
    assert Scores.of(total([])).f1 is None
    assert MacroScores.of([]).model_dump() == {
        "precision": None,
        "recall": None,
        "f1": None,
        "averaged": {"precision": 0, "recall": 0, "f1": 0},
    }


def test_fields_are_added_up_separately() -> None:
    nothing = dict.fromkeys(FactCategory, Counts())
    one = nothing | {FactCategory.EMAIL: Counts(1, 2, 3)}
    two = nothing | {FactCategory.EMAIL: Counts(4, 0, 0), FactCategory.LEADER: Counts(0, 1, 0)}
    assert total_fields([one, two]) == nothing | {
        FactCategory.EMAIL: Counts(5, 2, 3),
        FactCategory.LEADER: Counts(0, 1, 0),
    }
    assert total_fields([]) == nothing


def test_weak_fields_are_below_the_total_and_sorted() -> None:
    fields = {
        FactCategory.OVERVIEW: Counts(10),
        FactCategory.AUDIENCE: Counts(1, 0, 3),
        FactCategory.EMAIL: Counts(0, 0, 2),
        FactCategory.LEADER: Counts(),  # Nothing was measured, so nothing is weak.
    }
    assert weak_fields(fields) == [FactCategory.EMAIL, FactCategory.AUDIENCE]
    assert weak_fields({field: Counts(1, 1, 1) for field in FactCategory}) == []
    assert weak_fields({field: Counts() for field in FactCategory}) == []


# --- Confidence --------------------------------------------------------------


def company(confidence: float, counts: Counts, name: str = "acme.com") -> CompanyConfidence:
    return CompanyConfidence.of(name, confidence, Scores.of(counts))


def test_confidence_stands_next_to_the_measured_scores() -> None:
    item = company(0.9, Counts(3, 1, 2))
    assert (item.confidence, item.precision, item.recall, item.f1) == (0.9, 0.75, 0.6, 0.667)
    assert item.gap == 0.233
    assert company(0.5, Counts(1)).gap == -0.5
    assert company(0.5, Counts()).gap is None


def test_three_companies_are_too_few_for_means() -> None:
    companies = [company(0.89, Counts(1)), company(0.88, Counts(1)), company(0.73, Counts(1))]
    report = assess_confidence(companies)
    assert report.companies == companies
    assert [(item.start, item.end, item.companies) for item in report.ranges] == [
        (0.0, 0.5, 0),
        (0.5, 0.7, 0),
        (0.7, 0.8, 1),
        (0.8, 0.9, 2),
        (0.9, 1.0, 0),
    ]
    assert all(item.mean_confidence is item.mean_f1 is None for item in report.ranges)
    assert "3 profiles" in report.note and "not a calibration" in report.note


def test_range_with_enough_companies_has_means() -> None:
    enough = [company(0.8 + i / 100, Counts(1, 1, 1)) for i in range(MIN_COMPANIES_PER_RANGE)]
    top = assess_confidence(enough).ranges[3]
    assert (top.companies, top.mean_confidence, top.mean_f1) == (5, 0.82, 0.5)
    fewer = assess_confidence(enough[1:]).ranges[3]
    assert (fewer.companies, fewer.mean_confidence, fewer.mean_f1) == (4, None, None)


@pytest.mark.parametrize(
    ("confidence", "position"), [(0.0, 0), (0.499, 0), (0.5, 1), (0.9, 4), (1.0, 4)]
)
def test_every_confidence_is_in_exactly_one_range(confidence: float, position: int) -> None:
    ranges = assess_confidence([company(confidence, Counts(1))]).ranges
    assert [item.companies for item in ranges] == [int(i == position) for i in range(5)]


def test_profile_without_scores_is_in_no_range() -> None:
    assert sum(item.companies for item in assess_confidence([company(0.8, Counts())]).ranges) == 0
