"""The gate at and around every threshold, and every combination of what can hold a draft.

`test_gate.py` shows each rule once. Here the scores come from the real scorers, set one
case below, exactly at, and one case above each bar, because "at least" against "more
than" is the mistake a gate is most likely to carry.
"""

import pytest

from docpipe.application.evaluation.gate import NEEDS_REAL_MODEL, GateDecision, GateInput, decide
from docpipe.application.evaluation.scorers import (
    classification_accuracy,
    extraction_f1,
    high_band_precision,
)
from docpipe.domain.enums import NlpConfidence
from docpipe.domain.evaluation import ScoreResult
from tests.support.evaluation import entity, extraction_case, outcome, score

HIGH = NlpConfidence.HIGH


def gate(**overrides: object) -> GateDecision:
    values: dict[str, object] = {
        "kind": "ruleset", "provider": "stub", "scores": [score("extraction_f1", 0.9, 0.8)],
        "golden_size": 56, "baseline_golden_size": 56, "candidate_is_judge": False,
        "judge_agreement": None, "judge_min_agreement": 0.8,
    }  # fmt: skip
    return decide(GateInput.model_validate({**values, **overrides}))


def f1_with(found: int, of: int = 10) -> ScoreResult:
    """Extraction F1 when `found` of `of` expected entities are found and nothing else."""
    return extraction_f1([extraction_case(range(of))], [[entity(p) for p in range(found)]], 0.8)


def high_band_with(correct: int, wrong: int) -> ScoreResult:
    cases = [extraction_case([0]) for _ in range(correct + wrong)]
    outputs = [[entity(0, band=HIGH)]] * correct + [[entity(5, band=HIGH)]] * wrong
    return high_band_precision(cases, outputs, 0.98)


def accuracy_with(right: int, of: int = 20) -> ScoreResult:
    outcomes = [outcome("PERSON", "PERSON")] * right + [outcome("PERSON", "GPE")] * (of - right)
    return classification_accuracy(outcomes, 0.85)


@pytest.mark.parametrize(
    ("result", "passes"),
    [
        (f1_with(6, of=9), True),  # 12/15 = 0.800: exactly at the bar
        (f1_with(7, of=10), True),  # 14/17 = 0.824
        (f1_with(6, of=10), False),  # 12/16 = 0.750
        (high_band_with(49, 1), True),  # 0.980
        (high_band_with(50, 0), True),
        (high_band_with(48, 1), False),  # 0.9796
        (accuracy_with(17), True),  # 0.850
        (accuracy_with(18), True),
        (accuracy_with(16), False),  # 0.800
    ],
    ids=lambda value: f"{value.name}={value.value:.4f}" if isinstance(value, ScoreResult) else None,
)
def test_a_score_passes_the_gate_at_its_threshold_and_fails_just_under_it(
    result: ScoreResult, passes: bool
) -> None:
    kind = "prompt" if result.name == "classification_accuracy" else "ruleset"
    decision = gate(kind=kind, provider="anthropic", scores=[result])
    assert decision.passed is passes and decision.may_activate is passes
    if not passes:
        assert decision.reasons == [
            f"{result.name} {result.value:.3f} is below the threshold {result.threshold:.3f}"
        ]


def test_every_score_under_its_bar_is_named_in_the_order_scored() -> None:
    scores = [f1_with(6), score("operations", 0.0, None), high_band_with(48, 1), f1_with(9)]
    decision = gate(scores=scores, golden_size=50)
    assert decision.passed is False
    assert [reason.split()[0] for reason in decision.reasons] == [
        "extraction_f1",
        "high_band_precision",
        "the",
    ]
    assert decision.reasons[-1] == "the golden set shrank: 50 cases, the baseline had 56"


def test_a_draft_with_no_scores_at_all_is_not_held_back_by_the_gate_itself() -> None:
    assert gate(scores=[]).passed, "an empty evaluation is failed by its scorer, not by the gate"
    assert classification_accuracy([], 0.85).passed is False


@pytest.mark.parametrize(
    ("golden", "baseline", "passes"),
    [(56, 56, True), (57, 56, True), (55, 56, False), (0, 1, False), (0, 0, True), (1, None, True)],
)
def test_the_golden_set_may_grow_or_stay_but_never_shrink_below_the_baseline(
    golden: int, baseline: int | None, passes: bool
) -> None:
    decision = gate(golden_size=golden, baseline_golden_size=baseline)
    assert decision.passed is passes and decision.may_activate is passes
    assert any("shrank" in reason for reason in decision.reasons) is not passes


@pytest.mark.parametrize(
    ("kind", "provider", "may_activate"),
    [
        ("ruleset", "stub", True),  # a ruleset is judged by spaCy alone
        ("ruleset", "anthropic", True),
        ("prompt", "stub", False),
        ("ladder", "stub", False),
        ("prompt", "anthropic", True),
        ("prompt", "claude_cli", True),
        ("ladder", "claude_cli", True),
    ],
)
def test_only_a_real_model_can_put_a_prompt_or_ladder_live(
    kind: str, provider: str, may_activate: bool
) -> None:
    decision = gate(kind=kind, provider=provider)
    assert decision.passed, "the stub does not fail a draft; it only cannot activate it"
    assert decision.may_activate is may_activate
    assert decision.reasons == ([] if may_activate else [NEEDS_REAL_MODEL])


def test_a_draft_that_failed_is_not_also_told_it_needs_a_real_model() -> None:
    decision = gate(kind="prompt", provider="stub", scores=[accuracy_with(10)])
    assert decision.passed is False and decision.may_activate is False
    assert decision.reasons == ["classification_accuracy 0.500 is below the threshold 0.850"]


@pytest.mark.parametrize(
    ("agreement", "counted"),
    [(None, False), (0.0, False), (0.7999, False), (0.8, True), (0.8001, True), (1.0, True)],
)
def test_judge_verdicts_count_from_exactly_the_agreement_bar_upwards(
    agreement: float | None, counted: bool
) -> None:
    decision = gate(kind="prompt", provider="anthropic", judge_agreement=agreement)
    assert decision.judge_counted is counted
    assert decision.passed and decision.may_activate, "an untrusted judge never blocks a prompt"
    flagged = agreement is not None and not counted
    assert any("not counted" in reason for reason in decision.reasons) is flagged


@pytest.mark.parametrize(
    ("agreement", "passes", "shown"),
    [(None, False, "not measured"), (0.5, False, "0.500"), (0.7999, False, "0.800"),
     (0.8, True, ""), (0.95, True, "")],
)  # fmt: skip
def test_a_judge_prompt_draft_passes_only_if_the_judge_reaches_the_bar(
    agreement: float | None, passes: bool, shown: str
) -> None:
    decision = gate(
        kind="prompt", provider="anthropic", candidate_is_judge=True, judge_agreement=agreement
    )
    assert decision.passed is passes and decision.may_activate is passes
    if not passes:
        assert decision.reasons == [
            f"judge agreement with the golden labels is {shown}, below the bar 0.800"
        ]


def test_a_good_judge_prompt_draft_still_cannot_go_live_from_the_stub() -> None:
    decision = gate(kind="prompt", provider="stub", candidate_is_judge=True, judge_agreement=0.9)
    assert decision.passed and decision.judge_counted and decision.may_activate is False
    assert decision.reasons == [NEEDS_REAL_MODEL]


def test_the_agreement_bar_is_the_one_given_not_a_fixed_number() -> None:
    assert gate(kind="prompt", judge_agreement=0.6, judge_min_agreement=0.6).judge_counted
    assert not gate(kind="prompt", judge_agreement=0.9, judge_min_agreement=0.95).judge_counted
    assert gate(kind="prompt", judge_agreement=0.0, judge_min_agreement=0.0).judge_counted


def test_a_judge_score_under_its_bar_fails_the_gate_like_any_other_score() -> None:
    scores = [accuracy_with(20), score("judge_pass_rate", 0.7, 0.8)]
    decision = gate(kind="prompt", provider="anthropic", scores=scores, judge_agreement=0.9)
    assert decision.passed is False and decision.judge_counted
    assert decision.reasons == ["judge_pass_rate 0.700 is below the threshold 0.800"]
    reported_only = [accuracy_with(20), score("judge_pass_rate", 0.7, None)]
    assert gate(kind="prompt", provider="anthropic", scores=reported_only).passed


def test_every_failing_rule_adds_its_own_reason_and_none_hides_another() -> None:
    decision = gate(
        kind="prompt", provider="stub", scores=[accuracy_with(16)], golden_size=10,
        candidate_is_judge=True, judge_agreement=0.1,
    )  # fmt: skip
    assert decision.passed is False and decision.may_activate is False
    assert len(decision.reasons) == 3
    assert [word in reason for word, reason in zip(
        ["classification_accuracy", "shrank", "judge agreement"], decision.reasons, strict=True
    )] == [True, True, True]  # fmt: skip
