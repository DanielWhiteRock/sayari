"""The activation gate: whether a scored draft passes, and whether it may go live."""

from collections.abc import Sequence

from docpipe.application.evaluation.models import Kind, ScoreResult
from docpipe.domain.base import Frozen

STUB_PROVIDER = "stub"
NEEDS_REAL_MODEL = (
    "prompt and ladder drafts can only be activated by an evaluation against a real model "
    "(LLM_PROVIDER=anthropic or claude_cli)"
)


class GateInput(Frozen):
    kind: Kind
    provider: str
    scores: Sequence[ScoreResult]
    golden_size: int
    baseline_golden_size: int | None
    candidate_is_judge: bool
    judge_agreement: float | None
    judge_min_agreement: float


class GateDecision(Frozen):
    passed: bool
    may_activate: bool
    judge_counted: bool
    reasons: list[str]


def decide(gate: GateInput) -> GateDecision:
    """Apply the gate rules. Every reason a draft is held back is spelled out."""
    reasons = [
        f"{score.name} {score.value:.3f} is below the threshold {score.threshold:.3f}"
        for score in gate.scores
        if score.threshold is not None and not score.passed
    ]
    if gate.baseline_golden_size is not None and gate.golden_size < gate.baseline_golden_size:
        reasons.append(
            f"the golden set shrank: {gate.golden_size} cases, "
            f"the baseline had {gate.baseline_golden_size}"
        )
    agreement = gate.judge_agreement
    judge_counted = agreement is not None and agreement >= gate.judge_min_agreement
    if gate.candidate_is_judge and not judge_counted:
        shown = "not measured" if agreement is None else f"{agreement:.3f}"
        reasons.append(
            f"judge agreement with the golden labels is {shown}, "
            f"below the bar {gate.judge_min_agreement:.3f}"
        )
    passed = not reasons
    if agreement is not None and not judge_counted and not gate.candidate_is_judge:
        reasons.append(
            f"the judge agrees with the golden labels on {agreement:.3f} "
            f"(< {gate.judge_min_agreement:.3f}): its verdicts are not counted"
        )
    real_model = gate.kind == "ruleset" or gate.provider != STUB_PROVIDER
    if passed and not real_model:
        reasons.append(NEEDS_REAL_MODEL)
    return GateDecision(
        passed=passed,
        may_activate=passed and real_model,
        judge_counted=judge_counted,
        reasons=reasons,
    )
