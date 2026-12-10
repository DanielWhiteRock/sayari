"""Evaluation value types: thresholds, verdicts, outcomes and the report."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import Category
from docpipe.domain.evaluation import EvalReport, JudgeVerdict, ScoreResult, Thresholds
from tests.support.evaluation import outcome

RATES = [
    "extraction_f1",
    "classification_accuracy",
    "high_band_precision",
    "judge_min_agreement",
    "judge_min_pass_rate",
]


def thresholds(**overrides: object) -> Thresholds:
    return Thresholds.model_validate(dict.fromkeys(RATES, 0.9) | overrides)


def report(**overrides: object) -> EvalReport:
    fields: dict[str, object] = {
        "id": uuid4(),
        "created_at": datetime(2026, 12, 9, tzinfo=UTC),
        "kind": "prompt",
        "version": "classify_v1@2",
        "provider": "stub",
        "dataset": "default",
        "versions": {"ladder": 1},
        "golden_size": 40,
        "golden_fingerprint": "abc123",
        "scores": [],
        "judge_agreement": None,
        "judge_counted": False,
        "judge_verdicts": [],
        "cost": LlmUsage(input_tokens=0, output_tokens=0, latency_ms=0),
        "failures": [],
        "passed": True,
        "reasons": [],
        "activated": False,
    }
    return EvalReport.model_validate(fields | overrides)


@pytest.mark.parametrize("field", RATES)
@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_every_threshold_rate_must_be_a_share_between_zero_and_one(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        thresholds(**{field: bad})


@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_threshold_rates_accept_both_ends_of_the_range(edge: float) -> None:
    assert thresholds(extraction_f1=edge).extraction_f1 == edge


@pytest.mark.parametrize("field", RATES)
def test_a_thresholds_file_missing_a_rate_is_rejected(field: str) -> None:
    incomplete = {name: 0.9 for name in RATES if name != field}
    with pytest.raises(ValidationError):
        Thresholds.model_validate(incomplete)


def test_a_misspelled_threshold_is_rejected_instead_of_silently_ignored() -> None:
    with pytest.raises(ValidationError):
        thresholds(extraction_f_1=0.5)


def test_the_judge_looks_at_sixty_cases_unless_told_otherwise() -> None:
    assert thresholds().judge_max_cases == 60
    assert thresholds(judge_max_cases=1).judge_max_cases == 1


@pytest.mark.parametrize("bad", [0, -5])
def test_the_judge_must_be_allowed_at_least_one_case(bad: int) -> None:
    with pytest.raises(ValidationError):
        thresholds(judge_max_cases=bad)


@pytest.mark.parametrize("score", [1, 5])
def test_a_judge_score_runs_from_one_to_five(score: int) -> None:
    assert JudgeVerdict(passed=True, score=score, rationale="ok").score == score


@pytest.mark.parametrize("score", [0, 6, -1])
def test_a_judge_score_outside_one_to_five_is_rejected(score: int) -> None:
    with pytest.raises(ValidationError):
        JudgeVerdict(passed=False, score=score, rationale="off the scale")


def test_a_verdict_parsed_from_model_output_needs_all_three_fields() -> None:
    assert JudgeVerdict.model_validate_json('{"passed": true, "score": 4, "rationale": "fine"}')
    with pytest.raises(ValidationError):
        JudgeVerdict.model_validate_json('{"passed": true, "score": 4}')
    with pytest.raises(ValidationError):
        JudgeVerdict.model_validate_json('{"passed": true, "score": 4, "rationale": "x", "n": 1}')


@pytest.mark.parametrize(
    ("expected", "predicted", "correct"),
    [("COMPANY", "COMPANY", True), ("COMPANY", "PERSON", False), ("COMPANY", None, False)],
)
def test_an_outcome_is_correct_only_when_the_prediction_is_the_expected_label(
    expected: str, predicted: str | None, correct: bool
) -> None:
    assert outcome(expected, predicted).correct is correct


def test_an_unanswered_case_that_expected_unknown_counts_as_correct() -> None:
    unanswered = outcome("UNKNOWN", None)
    assert unanswered.result is None and unanswered.predicted is Category.UNKNOWN
    assert unanswered.correct


@pytest.mark.parametrize("kind", ["prompt", "ruleset", "ladder"])
def test_a_report_is_about_a_prompt_a_ruleset_or_a_ladder(kind: str) -> None:
    assert report(kind=kind).kind == kind


@pytest.mark.parametrize("kind", ["model", "Prompt", ""])
def test_a_report_about_anything_else_is_rejected(kind: str) -> None:
    with pytest.raises(ValidationError):
        report(kind=kind)


def test_a_report_survives_being_written_to_json_and_read_back() -> None:
    score = ScoreResult(name="f1", value=0.91, threshold=0.9, passed=True, details={"tp": 10})
    original = report(scores=[score], judge_agreement=0.8, reasons=["judge below agreement"])
    assert EvalReport.model_validate_json(original.model_dump_json()) == original
