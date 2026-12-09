"""Score a draft against the golden set, write the report, and activate it if it passes."""

from collections.abc import Callable
from uuid import uuid4

from docpipe.application.evaluation import report as reporting
from docpipe.application.evaluation.candidate import Candidate, activate, load_candidate
from docpipe.application.evaluation.gate import GateDecision, GateInput, decide
from docpipe.application.evaluation.judge import Judge, judge_agreement, judge_sample
from docpipe.application.evaluation.runner import (
    NO_USAGE,
    LadderRunner,
    add_usage,
    run_extraction_cases,
)
from docpipe.application.evaluation.scorers import (
    classification_accuracy,
    extraction_f1,
    high_band_precision,
    operations,
    ratio,
)
from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase, PromptVersion, Ruleset
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import ConfigStatus, Stage
from docpipe.domain.errors import LlmError
from docpipe.domain.evaluation import (
    ClassificationOutcome,
    EvalReport,
    JudgeVerdict,
    Kind,
    ScoreResult,
    Thresholds,
)
from docpipe.domain.ports import Classifier, Clock, ContextBuilder, Extractor
from docpipe.domain.repositories import UnitOfWork

Judged = list[tuple[ClassificationOutcome, JudgeVerdict]]


class _Measured(Frozen):
    scores: list[ScoreResult]
    failures: list[dict[str, object]]
    judged: Judged
    agreement: float | None
    cost: LlmUsage


class EvaluateAndActivate:
    def __init__(
        self,
        uow: UnitOfWork,
        extractor_for: Callable[[Ruleset], Extractor],
        classifier_for: Callable[[], Classifier],
        judge_for: Callable[[PromptVersion], Judge],
        context: ContextBuilder,
        reports: reporting.ReportStore,
        thresholds: Thresholds,
        provider: str,
        clock: Clock,
        dataset: str = "default",
    ) -> None:
        self._uow = uow
        self._extractor_for = extractor_for
        self._classifier_for = classifier_for
        self._judge_for = judge_for
        self._context = context
        self._reports = reports
        self._thresholds = thresholds
        self._provider = provider
        self._clock = clock
        self._dataset = dataset

    def execute(self, kind: Kind, version_or_id: str, activate: bool) -> EvalReport:
        """Raises InvalidConfig if the version does not exist. Nothing is activated on failure."""
        with self._uow.begin() as tx:
            candidate = load_candidate(tx, kind, version_or_id)
            extraction = tx.config.golden_cases(self._dataset, Stage.EXTRACTION)
            classification = tx.config.golden_cases(self._dataset, Stage.CLASSIFICATION)
        if candidate.uses_llm:
            measured = self._measure_classification(candidate, classification)
        else:
            measured = self._measure_extraction(candidate, extraction)
        golden = [*extraction, *classification]
        baseline = self._reports.baseline()
        decision = decide(
            GateInput(
                kind=kind,
                provider=self._provider,
                scores=measured.scores,
                golden_size=len(golden),
                baseline_golden_size=baseline.golden_size if baseline else None,
                candidate_is_judge=candidate.is_judge,
                judge_agreement=measured.agreement,
                judge_min_agreement=self._thresholds.judge_min_agreement,
            )
        )
        reasons = list(decision.reasons)
        activated = activate and self._activate(candidate, decision, reasons)
        report = EvalReport(
            id=uuid4(),
            created_at=self._clock.now(),
            kind=kind,
            version=version_or_id,
            provider=self._provider,
            dataset=self._dataset,
            versions=candidate.versions,
            golden_size=len(golden),
            golden_fingerprint=reporting.golden_fingerprint(golden),
            scores=measured.scores,
            judge_agreement=measured.agreement,
            judge_counted=decision.judge_counted,
            judge_verdicts=reporting.verdict_rows(measured.judged),
            cost=measured.cost,
            failures=measured.failures,
            passed=decision.passed,
            reasons=reasons,
            activated=activated,
        )
        self._reports.save(report)
        return report

    def _measure_extraction(self, candidate: Candidate, cases: list[GoldenCase]) -> _Measured:
        """A ruleset is judged by what spaCy finds with it. Needs no LLM."""
        outputs = run_extraction_cases(cases, self._extractor_for(candidate.ruleset))
        scores = [
            extraction_f1(cases, outputs, self._thresholds.extraction_f1),
            high_band_precision(cases, outputs, self._thresholds.high_band_precision),
        ]
        failures = reporting.extraction_failures(cases, outputs)
        return _Measured(scores=scores, failures=failures, judged=[], agreement=None, cost=NO_USAGE)

    def _measure_classification(self, candidate: Candidate, cases: list[GoldenCase]) -> _Measured:
        runner = LadderRunner(self._classifier_for(), self._context)
        run = runner.run(cases, candidate.ladder, candidate.templates)
        judged, judge_cost = self._judge(candidate, run.outcomes)
        agreement = judge_agreement(judged)
        scores = [
            classification_accuracy(run.outcomes, self._thresholds.classification_accuracy),
            operations(run.outcomes, run.calls, run.failed_calls, run.usage),
        ]
        if judged:
            scores.append(self._judge_score(judged, agreement))
        return _Measured(
            scores=scores,
            failures=reporting.classification_failures(run.outcomes),
            judged=judged,
            agreement=agreement,
            cost=add_usage(run.usage, judge_cost),
        )

    def _judge(
        self, candidate: Candidate, outcomes: list[ClassificationOutcome]
    ) -> tuple[Judged, LlmUsage]:
        """A verdict for a sample of the answers a model gave. A failed judge call is skipped."""
        if candidate.judge_prompt is None:
            return [], NO_USAGE
        judge = self._judge_for(candidate.judge_prompt)
        judged: Judged = []
        cost = NO_USAGE
        for outcome in judge_sample(outcomes, self._thresholds.judge_max_cases):
            if outcome.result is None:
                continue
            try:
                judgement = judge.judge(outcome.token, outcome.result)
            except LlmError as error:
                cost = add_usage(cost, error.usage)
                continue
            cost = add_usage(cost, judgement.usage)
            judged.append((outcome, judgement.verdict))
        return judged, cost

    def _judge_score(self, judged: Judged, agreement: float | None) -> ScoreResult:
        """The judge's pass rate. It gates only when the judge has earned trust."""
        trusted = agreement is not None and agreement >= self._thresholds.judge_min_agreement
        value = ratio(sum(verdict.passed for _, verdict in judged), len(judged))
        threshold = self._thresholds.judge_min_pass_rate if trusted else None
        return ScoreResult(
            name="judge_pass_rate",
            value=value,
            threshold=threshold,
            passed=threshold is None or value >= threshold,
            details={"verdicts": len(judged), "agreement_with_golden": agreement},
        )

    def _activate(self, candidate: Candidate, decision: GateDecision, reasons: list[str]) -> bool:
        if not decision.may_activate:
            return False
        with self._uow.begin() as tx:
            current = load_candidate(tx, candidate.kind, candidate.version)
            if current.status is not ConfigStatus.DRAFT:
                reasons.append(
                    f"{candidate.kind} {candidate.version} is {current.status.value}, "
                    "not a draft: nothing to activate"
                )
                return False
            activate(tx, current)
        return True
