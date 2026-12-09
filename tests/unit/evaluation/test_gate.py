"""The activation gate."""

from docpipe.application.evaluation.gate import GateInput, decide
from tests.support.evaluation import score


def gate(**overrides: object) -> GateInput:
    values: dict[str, object] = {
        "kind": "ruleset", "provider": "stub", "scores": [score("extraction_f1", 0.9, 0.8)],
        "golden_size": 56, "baseline_golden_size": 56, "candidate_is_judge": False,
        "judge_agreement": None, "judge_min_agreement": 0.8,
    }  # fmt: skip
    return GateInput.model_validate({**values, **overrides})


def test_ruleset_passing_every_threshold_may_be_activated_without_a_key() -> None:
    decision = decide(gate())
    assert decision.passed and decision.may_activate and decision.reasons == []


def test_a_score_below_its_threshold_fails_with_the_numbers() -> None:
    scores = [score("extraction_f1", 0.9, 0.8), score("high_band_precision", 0.9, 0.98)]
    decision = decide(gate(scores=scores))
    assert decision.passed is False and decision.may_activate is False
    assert decision.reasons == ["high_band_precision 0.900 is below the threshold 0.980"]


def test_scores_without_a_threshold_never_fail_the_gate() -> None:
    assert decide(gate(scores=[score("operations", 0.0, None)])).passed


def test_gate_fails_if_golden_set_shrank_against_baseline() -> None:
    decision = decide(gate(golden_size=55))
    assert decision.passed is False
    assert decision.reasons == ["the golden set shrank: 55 cases, the baseline had 56"]
    assert decide(gate(golden_size=57)).passed
    assert decide(gate(baseline_golden_size=None)).passed


def test_prompt_and_ladder_pass_but_are_not_activated_on_the_stub() -> None:
    for kind in ("prompt", "ladder"):
        decision = decide(gate(kind=kind, scores=[score("classification_accuracy", 0.9, 0.85)]))
        assert decision.passed and decision.may_activate is False
        assert "real model" in decision.reasons[0]
        real = decide(gate(kind=kind, provider="anthropic"))
        assert real.passed and real.may_activate and real.reasons == []


def test_judge_below_its_bar_is_flagged_but_does_not_fail_the_gate() -> None:
    decision = decide(gate(kind="prompt", provider="anthropic", judge_agreement=0.5))
    assert decision.passed and decision.judge_counted is False
    assert decision.reasons == [
        "the judge agrees with the golden labels on 0.500 (< 0.800): its verdicts are not counted"
    ]
    trusted = decide(gate(kind="prompt", provider="anthropic", judge_agreement=0.8))
    assert trusted.judge_counted and trusted.reasons == []


def test_a_judge_prompt_draft_needs_the_judge_to_reach_its_bar() -> None:
    weak = decide(gate(kind="prompt", provider="anthropic", candidate_is_judge=True,
                       judge_agreement=0.5))  # fmt: skip
    assert weak.passed is False and weak.may_activate is False
    missing = decide(gate(kind="prompt", provider="anthropic", candidate_is_judge=True))
    assert missing.passed is False
