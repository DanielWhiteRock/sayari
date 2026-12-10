"""Deterministic scorers."""

from typing import Any, cast

import pytest

from docpipe.application.evaluation.scorers import (
    classification_accuracy,
    extraction_f1,
    high_band_precision,
    operations,
)
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import NlpConfidence
from tests.support.evaluation import entity, extraction_case, outcome

HIGH = NlpConfidence.HIGH


def nested(value: object) -> dict[str, Any]:
    """A nested part of a score's details, which are typed as plain objects."""
    return cast(dict[str, Any], value)


def test_extraction_f1_on_known_counts() -> None:
    case = extraction_case(range(10))
    found = [entity(p) for p in range(8)]
    found += [entity(8).model_copy(update={"char_end": 52, "text": "Indi"})]
    found += [entity(9).model_copy(update={"char_end": 58, "text": "Juli"})]
    result = extraction_f1([case], [found], threshold=0.8)
    assert result.value == pytest.approx(0.8) and result.passed
    assert (result.details["true_positives"], result.details["false_positives"]) == (8, 2)
    assert result.details["false_negatives"] == 2
    assert extraction_f1([case], [found], threshold=0.81).passed is False


def test_extraction_f1_reports_each_type() -> None:
    cases = [extraction_case([0, 1]), extraction_case([2, 3], "ORG")]
    outputs = [[entity(0), entity(1)], [entity(2, "ORG")]]
    per_type = nested(extraction_f1(cases, outputs, threshold=0.5).details["per_type"])
    assert per_type["PERSON"] == {"recall": 1.0, "type_agreement": 1.0, "expected": 2}
    assert per_type["ORG"]["recall"] == 0.5


def test_extraction_f1_with_nothing_expected_and_nothing_found_is_perfect() -> None:
    assert extraction_f1([extraction_case([])], [[]], threshold=0.8).value == 1.0
    assert extraction_f1([extraction_case([0])], [[]], threshold=0.8).value == 0.0
    assert extraction_f1([extraction_case([])], [[entity(0)]], threshold=0.8).value == 0.0
    assert extraction_f1([], [], threshold=0.8).value == 1.0


def test_extraction_outputs_must_match_the_cases() -> None:
    with pytest.raises(ValueError, match="one output per case"):
        extraction_f1([extraction_case([0])], [], threshold=0.8)


def test_high_band_precision_only_counts_high_tokens() -> None:
    case = extraction_case([0, 1, 2])
    found = [entity(0, band=HIGH), entity(1, band=HIGH), entity(5, band=HIGH), entity(7)]
    result = high_band_precision([case], [found], threshold=0.98)
    assert result.value == pytest.approx(2 / 3) and result.passed is False
    assert result.details == {"high_tokens": 3, "correct": 2}
    only_low = high_band_precision([case], [[entity(7)]], threshold=0.98)
    assert only_low.value == 1.0 and only_low.passed


def test_classification_accuracy_and_confusion_matrix_counts() -> None:
    outcomes = [
        outcome("PERSON", "PERSON"), outcome("PERSON", "PERSON"), outcome("PERSON", "COMPANY"),
        outcome("COMPANY", "COMPANY"), outcome("GPE", None),
    ]  # fmt: skip
    result = classification_accuracy(outcomes, threshold=0.85)
    assert result.value == pytest.approx(0.6) and result.passed is False
    assert result.details["confusion"] == {
        "PERSON": {"PERSON": 2, "COMPANY": 1}, "COMPANY": {"COMPANY": 1}, "GPE": {"UNKNOWN": 1},
    }  # fmt: skip
    per_category = nested(result.details["per_category"])
    assert per_category["PERSON"] == {"precision": 1.0, "recall": pytest.approx(2 / 3)}
    assert per_category["COMPANY"] == {"precision": 0.5, "recall": 1.0}
    assert per_category["GPE"] == {"precision": 0.0, "recall": 0.0}


def test_classification_accuracy_of_no_cases_fails() -> None:
    result = classification_accuracy([], threshold=0.85)
    assert result.value == 0.0 and result.passed is False


def test_operations_reports_escalation_and_valid_output_rate() -> None:
    outcomes = [outcome("PERSON", "PERSON", tier=1)] * 3 + [outcome("PERSON", "PERSON", tier=2)]
    usage = LlmUsage(input_tokens=1000, output_tokens=200, latency_ms=900)
    result = operations(outcomes, calls=4, failed_calls=1, usage=usage)
    assert result.threshold is None and result.passed
    assert result.details["resolved_at_tier"] == {"1": 0.75, "2": 0.25}
    assert result.details["valid_output_rate"] == 0.75
    assert result.details["input_tokens"] == 1000 and result.details["mean_latency_ms"] == 225


def with_expected(case: GoldenCase, **changes: object) -> GoldenCase:
    """The case with its first expected entity changed, or with case-level fields added."""
    expected = {**case.expected}
    entity_changes = {k: v for k, v in changes.items() if k in ("alt_types", "optional", "type")}
    if entity_changes:
        entities = cast(list[dict[str, object]], expected["entities"])
        expected["entities"] = [
            {**entities[0], **entity_changes},
            *entities[1:],
        ]
    if "annotated_types" in changes:
        expected["annotated_types"] = changes["annotated_types"]
    return case.model_copy(update={"expected": expected})


def test_an_alternative_type_is_accepted() -> None:
    case = with_expected(extraction_case([0], "FAC"), alt_types=["LOC"])
    assert extraction_f1([case], [[entity(0, "LOC")]], threshold=0.8).value == 1.0
    assert extraction_f1([case], [[entity(0, "FAC")]], threshold=0.8).value == 1.0
    other = extraction_f1([case], [[entity(0, "PERSON")]], threshold=0.8)
    assert other.value == 1.0 and other.details["type_agreement"] == 0.0


def test_an_optional_entity_is_neither_required_nor_an_error() -> None:
    case = with_expected(extraction_case([0, 1]), optional=True)
    both = extraction_f1([case], [[entity(0), entity(1)]], threshold=0.8)
    assert both.value == 1.0 and both.details["true_positives"] == 1
    assert extraction_f1([case], [[entity(1)]], threshold=0.8).value == 1.0
    wrong_type = extraction_f1([case], [[entity(0, "ORG"), entity(1)]], threshold=0.8)
    assert wrong_type.value == 1.0, "a find on an optional span never counts against the system"


def test_a_find_overlapping_an_optional_span_is_ignored() -> None:
    case = with_expected(extraction_case([0, 1]), optional=True)
    shorter = entity(0).model_copy(update={"char_end": 3, "text": "Alp"})
    assert extraction_f1([case], [[shorter, entity(1)]], threshold=0.8).value == 1.0


def test_a_dataset_that_annotates_only_some_types_ignores_the_rest() -> None:
    case = with_expected(extraction_case([0, 1], "LOC"), annotated_types=["PERSON", "LOC", "ORG"])
    found = [entity(0, "GPE"), entity(1, "FAC"), entity(4, "CARDINAL"), entity(5, "COMPANY")]
    result = extraction_f1([case], [found], threshold=0.8)
    assert result.details["true_positives"] == 2
    assert result.details["type_agreement"] == 1.0, "GPE and FAC count as LOC when coarse"
    assert result.details["false_positives"] == 1, "COMPANY is ORG, annotated, and not expected"
    high = [entity(0, "GPE", HIGH), entity(4, "CARDINAL", HIGH), entity(5, "ORG", HIGH)]
    band = high_band_precision([case], [high], threshold=0.98)
    assert band.details == {"high_tokens": 2, "correct": 1}


def test_high_band_ignores_optional_spans() -> None:
    case = with_expected(extraction_case([0, 1]), optional=True)
    band = high_band_precision([case], [[entity(0, band=HIGH), entity(1, band=HIGH)]], 0.98)
    assert band.details == {"high_tokens": 1, "correct": 1}


def test_extraction_score_is_about_spans_and_reports_type_agreement_apart() -> None:
    case = extraction_case(range(4))
    found = [entity(0), entity(1), entity(2, "ORG"), entity(3, "GPE")]
    result = extraction_f1([case], [found], threshold=0.8)
    assert result.value == 1.0, "the span was found; the label is the classifier's to settle"
    assert result.details["type_agreement"] == 0.5
    per_type = nested(result.details["per_type"])["PERSON"]
    assert per_type["recall"] == 1.0 and per_type["type_agreement"] == 0.5


def test_a_high_token_with_the_wrong_type_counts_against_the_high_band() -> None:
    case = extraction_case(range(2))
    found = [entity(0, band=HIGH), entity(1, "ORG", band=HIGH)]
    band = high_band_precision([case], [found], threshold=0.98)
    assert band.details == {"high_tokens": 2, "correct": 1}
