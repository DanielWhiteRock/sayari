"""Deterministic scorers."""

import pytest

from docpipe.application.evaluation.scorers import (
    classification_accuracy,
    extraction_f1,
    high_band_precision,
    operations,
)
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import NlpConfidence
from tests.support.evaluation import entity, extraction_case, outcome

HIGH = NlpConfidence.HIGH


def test_extraction_f1_on_known_counts() -> None:
    case = extraction_case(range(10))
    found = [entity(p) for p in range(8)]
    found += [entity(8, "ORG"), entity(9).model_copy(update={"char_end": 58, "text": "Juli"})]
    result = extraction_f1([case], [found], threshold=0.8)
    assert result.value == pytest.approx(0.8) and result.passed
    assert (result.details["true_positives"], result.details["false_positives"]) == (8, 2)
    assert result.details["false_negatives"] == 2
    assert extraction_f1([case], [found], threshold=0.81).passed is False


def test_extraction_f1_reports_each_type() -> None:
    cases = [extraction_case([0, 1]), extraction_case([2, 3], "ORG")]
    outputs = [[entity(0), entity(1)], [entity(2, "ORG")]]
    per_type = extraction_f1(cases, outputs, threshold=0.5).details["per_type"]
    assert per_type["PERSON"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "expected": 2}
    assert per_type["ORG"]["recall"] == 0.5 and per_type["ORG"]["precision"] == 1.0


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
    per_category = result.details["per_category"]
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
