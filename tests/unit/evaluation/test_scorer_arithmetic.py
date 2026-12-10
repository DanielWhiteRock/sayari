"""The scorers' numbers, worked out by hand for small cases.

Each case states the counts it sets up in its name or a comment, so the expected value
can be checked with pencil and paper: precision = TP / (TP + FP), recall = TP / (TP + FN),
F1 = 2TP / (2TP + FP + FN).
"""

from typing import Any
from uuid import uuid4

import pytest

from docpipe.application.evaluation.scorers import (
    CaseMatch,
    classification_accuracy,
    extraction_f1,
    f1_of,
    high_band_precision,
    operations,
    ratio,
)
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import ExtractedEntity, LlmUsage
from docpipe.domain.enums import NlpConfidence, Stage
from tests.support.evaluation import TEXT, entity, extraction_case, outcome

HIGH, REVIEW = NlpConfidence.HIGH, NlpConfidence.REVIEW
NO_USAGE = LlmUsage(input_tokens=0, output_tokens=0, latency_ms=0)


def case_of(*expected: tuple[int, str] | dict[str, object], **fields: object) -> GoldenCase:
    """An extraction case over the ten-word text. Each entity is (position, type) or a
    dict with `position`, `type` and any of `alt_types`, `optional`."""
    entities = []
    for item in expected:
        spec = {"position": item[0], "type": item[1]} if isinstance(item, tuple) else dict(item)
        start = int(str(spec.pop("position"))) * 6
        entities.append(
            {"text": TEXT[start : start + 5], "char_start": start, "char_end": start + 5, **spec}
        )
    return GoldenCase(
        id=uuid4(), dataset="default", target_stage=Stage.EXTRACTION, text=TEXT,
        expected={"entities": entities, **fields},
    )  # fmt: skip


def table(details: dict[str, object], name: str) -> dict[str, Any]:
    """One of the nested tables of a score's details."""
    found = details[name]
    assert isinstance(found, dict)
    return found


def part_of(position: int, nlp_type: str = "PERSON") -> ExtractedEntity:
    """A find that overlaps the word at `position` without matching its span."""
    return entity(position, nlp_type).model_copy(
        update={"char_end": position * 6 + 3, "text": TEXT[position * 6 : position * 6 + 3]}
    )


@pytest.mark.parametrize(
    ("true_pos", "false_pos", "false_neg", "expected"),
    [
        (3, 1, 2, (0.75, 0.6, 2 / 3)),
        (1, 0, 3, (1.0, 0.25, 0.4)),
        (1, 3, 0, (0.25, 1.0, 0.4)),
        (5, 0, 0, (1.0, 1.0, 1.0)),
        (0, 5, 0, (0.0, 0.0, 0.0)),
        (0, 0, 4, (0.0, 0.0, 0.0)),
        (0, 2, 2, (0.0, 0.0, 0.0)),
        (0, 0, 0, (1.0, 1.0, 1.0)),  # nothing expected, nothing found: nothing went wrong
    ],
)
def test_precision_recall_and_f1_from_counts(
    true_pos: int, false_pos: int, false_neg: int, expected: tuple[float, float, float]
) -> None:
    assert f1_of(true_pos, false_pos, false_neg) == pytest.approx(expected)


def test_a_ratio_of_nothing_is_the_stated_default() -> None:
    assert ratio(0, 0) == 0.0 and ratio(0, 0, empty=1.0) == 1.0
    assert ratio(1, 4) == 0.25 and ratio(0, 4, empty=1.0) == 0.0


def test_f1_is_pooled_over_all_cases_not_averaged_per_case() -> None:
    """One perfect small case and one empty-handed large one: TP 1, FP 0, FN 9.
    Pooled F1 is 2/11; the mean of the two cases' F1 would be a flattering 0.5."""
    cases = [extraction_case([0]), extraction_case(range(1, 10))]
    result = extraction_f1(cases, [[entity(0)], []], threshold=0.1)
    assert result.value == pytest.approx(2 / 11)
    assert (result.details["precision"], result.details["recall"]) == (1.0, pytest.approx(0.1))


def test_a_find_that_only_overlaps_an_entity_is_both_a_false_find_and_a_miss() -> None:
    # expected 4; found 2 exact, 1 partial, 1 elsewhere: TP 2, FP 2, FN 2 -> all three 0.5
    case = extraction_case(range(4))
    found = [entity(0), entity(1), part_of(2), entity(8)]
    details = extraction_f1([case], [found], threshold=0.5).details
    assert (details["true_positives"], details["false_positives"]) == (2, 2)
    assert details["false_negatives"] == 2
    assert (details["precision"], details["recall"]) == (0.5, 0.5)


def test_recall_and_label_agreement_are_reported_for_each_expected_type() -> None:
    # PERSON: 3 expected, 2 found, 1 of them labelled PERSON. ORG: 2 expected, none found.
    case = case_of((0, "PERSON"), (1, "PERSON"), (2, "PERSON"), (3, "ORG"), (4, "ORG"))
    found = [entity(0, "PERSON"), entity(1, "GPE"), entity(7, "DATE"), entity(8, "DATE")]
    result = extraction_f1([case], [found], threshold=0.0)
    assert result.details["per_type"] == {
        "ORG": {"recall": 0.0, "type_agreement": 0.0, "expected": 2},
        "PERSON": {"recall": pytest.approx(2 / 3), "type_agreement": 0.5, "expected": 3},
    }
    assert result.details["unexpected_by_type"] == {"DATE": 2}
    assert result.details["type_agreement"] == 0.5
    assert result.value == pytest.approx(2 * 2 / (2 * 2 + 2 + 3))


def test_unexpected_finds_are_counted_under_the_label_the_extractor_gave() -> None:
    found = [entity(5, "ORG"), entity(6, "ORG"), entity(7, "CARDINAL"), entity(0)]
    details = extraction_f1([extraction_case([0])], [found], threshold=0.0).details
    assert details["unexpected_by_type"] == {"CARDINAL": 1, "ORG": 2}
    assert list(details["unexpected_by_type"]) == ["CARDINAL", "ORG"], "sorted for a stable report"


def test_label_agreement_with_no_span_found_is_reported_as_perfect_not_zero() -> None:
    result = extraction_f1([extraction_case([0, 1])], [[]], threshold=0.5)
    assert result.value == 0.0 and result.details["type_agreement"] == 1.0


def test_an_alternative_label_counts_as_agreement_and_any_other_label_does_not() -> None:
    case = case_of({"position": 0, "type": "FAC", "alt_types": ["LOC", "GPE"]}, (1, "ORG"))
    for label, agreement in [("FAC", 1.0), ("LOC", 1.0), ("GPE", 1.0), ("ORG", 0.5)]:
        details = extraction_f1([case], [[entity(0, label), entity(1, "ORG")]], 0.0).details
        assert details["type_agreement"] == agreement, label
        assert table(details, "per_type")["FAC"]["type_agreement"] == (
            1.0 if agreement == 1.0 else 0.0
        )


def test_optional_entities_leave_every_count_alone_found_or_not() -> None:
    # required: 0 and 1. optional: 2 and 3. found: 0, the optional 2, part of the optional 3.
    case = case_of(
        (0, "PERSON"), (1, "PERSON"),
        {"position": 2, "type": "PERSON", "optional": True},
        {"position": 3, "type": "DATE", "optional": True},
    )  # fmt: skip
    details = extraction_f1([case], [[entity(0), entity(2), part_of(3)]], threshold=0.0).details
    assert (details["true_positives"], details["false_positives"]) == (1, 0)
    assert details["false_negatives"] == 1
    assert details["per_type"] == {"PERSON": {"recall": 0.5, "type_agreement": 1.0, "expected": 2}}


def test_a_case_annotated_for_some_types_scores_only_those_types() -> None:
    # annotated for PERSON and LOC. GPE and FAC are LOC in that scheme; COMPANY is ORG: unseen.
    case = case_of((0, "PERSON"), (1, "LOC"), annotated_types=["PERSON", "LOC"])
    found = [entity(0, "CARDINAL"), entity(1, "GPE"), entity(4, "FAC"), entity(5, "ORG"),
             entity(6, "MONEY"), entity(7, "PERSON")]  # fmt: skip
    details = extraction_f1([case], [found], threshold=0.0).details
    assert details["true_positives"] == 2, "the span decides a hit, whatever the label"
    assert details["unexpected_by_type"] == {"FAC": 1, "PERSON": 1}
    assert details["type_agreement"] == 0.5, "CARDINAL is not PERSON; GPE is LOC"


def test_the_same_span_found_twice_counts_once() -> None:
    result = extraction_f1([extraction_case([0, 1])], [[entity(0), entity(0, "ORG")]], 0.0)
    assert table(result.details, "per_type")["PERSON"]["expected"] == 2
    assert result.details["recall"] == 0.5


def test_a_case_match_lists_hits_extras_and_misses_apart() -> None:
    case = case_of((0, "PERSON"), (1, "ORG"), {"position": 2, "type": "GPE", "optional": True})
    match = CaseMatch(case, [entity(1, "PERSON"), entity(2, "GPE"), entity(9, "DATE")])
    assert [(target.text, found.nlp_entity_type) for target, found in match.hits] == [
        ("Bravo", "PERSON")
    ]
    assert [item.text for item in match.extra] == ["Julia"]
    assert [item.text for item in match.missed] == ["Alpha"]
    assert match.type_agrees(*match.hits[0]) is False


@pytest.mark.parametrize(
    ("correct", "wrong", "passes"), [(49, 1, True), (48, 1, False), (98, 2, True), (97, 2, False)]
)
def test_high_band_precision_at_and_just_under_its_threshold(
    correct: int, wrong: int, passes: bool
) -> None:
    """0.98 means one mistake in fifty `high` tokens is the most that is tolerated."""
    cases = [extraction_case([0]) for _ in range(correct + wrong)]
    outputs = [[entity(0, band=HIGH)] for _ in range(correct)]
    outputs += [[entity(5, band=HIGH)] for _ in range(wrong)]
    result = high_band_precision(cases, outputs, threshold=0.98)
    assert result.value == pytest.approx(correct / (correct + wrong))
    assert result.passed is passes
    assert result.details == {"high_tokens": correct + wrong, "correct": correct}


def test_review_and_low_tokens_are_not_part_of_the_high_band() -> None:
    case = extraction_case([0, 1, 2])
    found = [entity(0, band=HIGH), entity(1, "ORG", band=REVIEW), entity(7, band=REVIEW), entity(8)]
    result = high_band_precision([case], [found], threshold=0.98)
    assert result.details == {"high_tokens": 1, "correct": 1} and result.value == 1.0


def test_a_high_token_that_only_overlaps_an_entity_is_a_high_band_mistake() -> None:
    found = [entity(0, band=HIGH), part_of(1).model_copy(update={"nlp_confidence": HIGH})]
    result = high_band_precision([extraction_case([0, 1])], [found], threshold=0.98)
    assert result.value == 0.5 and result.passed is False


@pytest.mark.parametrize(("right", "total", "passes"), [(17, 20, True), (16, 20, False)])
def test_classification_accuracy_at_and_just_under_its_threshold(
    right: int, total: int, passes: bool
) -> None:
    outcomes = [outcome("PERSON", "PERSON")] * right
    outcomes += [outcome("PERSON", "COMPANY")] * (total - right)
    result = classification_accuracy(outcomes, threshold=0.85)
    assert result.value == pytest.approx(right / total) and result.passed is passes
    assert result.details["cases"] == total


def test_per_category_precision_and_recall_from_a_confusion_matrix() -> None:
    #            predicted: GPE  LOC  UNKNOWN
    # expected GPE           3    1    0      recall 3/4
    # expected LOC           2    1    1      recall 1/4
    # precision GPE 3/5, LOC 1/2
    outcomes = [outcome("GPE", "GPE")] * 3 + [outcome("GPE", "LOC")]
    outcomes += [outcome("LOC", "GPE")] * 2 + [outcome("LOC", "LOC"), outcome("LOC", None)]
    result = classification_accuracy(outcomes, threshold=0.5)
    assert result.value == 0.5 and result.passed
    assert result.details["per_category"] == {
        "GPE": {"precision": 0.6, "recall": 0.75},
        "LOC": {"precision": 0.5, "recall": 0.25},
    }
    assert table(result.details, "confusion")["LOC"] == {"GPE": 2, "LOC": 1, "UNKNOWN": 1}


def test_a_candidate_correctly_rejected_counts_as_a_correct_classification() -> None:
    outcomes = [outcome("NOT_ENTITY", "NOT_ENTITY"), outcome("NOT_ENTITY", "PERSON")]
    result = classification_accuracy(outcomes, threshold=0.5)
    assert result.value == 0.5
    assert table(result.details, "per_category")["NOT_ENTITY"] == {"precision": 1.0, "recall": 0.5}


@pytest.mark.parametrize(
    ("calls", "failed", "latency", "rate", "mean"),
    [(0, 0, 0, 1.0, 0), (4, 4, 400, 0.0, 100), (3, 1, 1000, 2 / 3, 333), (1, 0, 999, 1.0, 999)],
)
def test_operations_is_reported_for_any_run_and_never_gates(
    calls: int, failed: int, latency: int, rate: float, mean: int
) -> None:
    usage = LlmUsage(input_tokens=10 * calls, output_tokens=calls, latency_ms=latency)
    result = operations([], calls=calls, failed_calls=failed, usage=usage)
    assert result.value == pytest.approx(rate) and result.threshold is None and result.passed
    assert result.details["valid_output_rate"] == pytest.approx(rate)
    assert result.details["mean_latency_ms"] == mean
    assert result.details["llm_calls"] == calls and result.details["resolved_at_tier"] == {}


def test_operations_shows_the_share_of_cases_settled_at_each_tier_in_tier_order() -> None:
    outcomes = [outcome("PERSON", "PERSON", tier=3)] + [outcome("PERSON", "PERSON", tier=1)] * 6
    outcomes += [outcome("PERSON", None, tier=3)]
    shares = operations(outcomes, 8, 0, NO_USAGE).details["resolved_at_tier"]
    assert shares == {"1": 0.75, "3": 0.25} and list(shares) == ["1", "3"]
