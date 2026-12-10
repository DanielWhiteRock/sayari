"""Scoring a draft against the golden set and activating it only if it passes."""

import json
from pathlib import Path
from typing import cast
from uuid import UUID

import pytest

from docpipe.application.context import OffsetContextBuilder
from docpipe.application.evaluation.evaluate import EvaluateAndActivate
from docpipe.application.evaluation.judge import Judge, StubJudge
from docpipe.domain.config_models import GoldenCase, NewTier, RulerPattern, RulesetChanges
from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    LlmUsage,
    TokenClassification,
    TokenToClassify,
)
from docpipe.domain.enums import Category, NlpConfidence, PromptKind, Stage
from docpipe.domain.errors import InvalidConfig, LlmUnavailable
from docpipe.domain.evaluation import EvalReport, Judgement, JudgeVerdict
from docpipe.domain.ports import Classifier
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.eval.files import FileReportStore, load_thresholds
from docpipe.infrastructure.llm.stub_classifier import StubClassifier
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES
from tests.support.classification import rows
from tests.support.fakes import FakeClock, RecordingSleeper

SEEDS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "seeds"
USAGE = LlmUsage(input_tokens=100, output_tokens=20, latency_ms=5)
EVERY_WORD = RulerPattern(
    label="JUNK", pattern=[{"IS_ALPHA": True}], confidence=NlpConfidence.REVIEW
)
ZIP = RulerPattern(label="ZIP", pattern=[{"SHAPE": "ddddd"}], confidence=NlpConfidence.REVIEW)


class GoldenClassifier:
    """Answers with the golden label, so classification accuracy is 1.0."""

    def __init__(self, uow: SqlUnitOfWork, fail_first: int = 0) -> None:
        with uow.begin() as tx:
            cases = tx.config.golden_cases("default", Stage.CLASSIFICATION)
        self._cases = cases
        self._fail = fail_first
        self.calls = 0

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        self.calls += 1
        if self.calls <= self._fail:
            raise LlmUnavailable("down", raw_request={})
        results = [
            TokenClassification(
                token_id=token.token_id,
                classification=self._label(token),
                confidence=0.95,
                reasoning="Golden.",
            )
            for token in request.tokens
        ]
        return ClassificationResponse(results=results, usage=USAGE, raw_request={}, raw_response={})

    def _label(self, token: TokenToClassify) -> Category:
        """The same word can have different labels; the context says which case it is."""
        for case in self._cases:
            if case.expected["token"] == token.text and token.context.strip() in case.text:
                return Category(str(case.expected["classification"]))
        raise AssertionError(f"no golden case for {token.text!r}")


class RejectingJudge:
    def judge(self, token: TokenToClassify, result: TokenClassification) -> Judgement:
        verdict = JudgeVerdict(passed=False, score=1, rationale="No.")
        return Judgement(verdict=verdict, usage=USAGE)


def no_classifier() -> Classifier:
    raise AssertionError("a ruleset evaluation must not build a classifier")


def evaluation(
    uow: SqlUnitOfWork, reports: Path, classifier: Classifier | None = None,
    judge: Judge | None = None, provider: str = "stub",
) -> EvaluateAndActivate:  # fmt: skip
    chosen = classifier or StubClassifier(0, RecordingSleeper())
    return EvaluateAndActivate(
        uow=uow,
        extractor_for=lambda ruleset: SpacyExtractor(ruleset, SPACY_DEFAULT_TYPES),
        classifier_for=(lambda: chosen) if classifier or provider != "none" else no_classifier,
        judge_for=lambda prompt: judge or StubJudge(),
        context=OffsetContextBuilder(max_sentence_chars=500),
        reports=FileReportStore(reports),
        thresholds=load_thresholds(SEEDS / "eval_thresholds.json"),
        provider=provider,
        clock=FakeClock(),
    )


def ruleset_draft(uow: SqlUnitOfWork, changes: RulesetChanges) -> str:
    with uow.begin() as tx:
        return str(tx.config.create_ruleset_draft(changes, "test").version)


def prompt_draft(uow: SqlUnitOfWork, name: str = "classify_v1") -> str:
    kind = PromptKind.JUDGE if name.startswith("judge") else PromptKind.CLASSIFICATION
    with uow.begin() as tx:
        return str(tx.config.create_prompt_draft(name, kind, "New wording.", "test").id)


def statuses(uow: SqlUnitOfWork, table: str, column: str) -> list[tuple[object, ...]]:
    return rows(uow, f"select distinct {column}, status from {table} order by 1")


def test_seed_ruleset_meets_the_thresholds(seeded: SqlUnitOfWork, tmp_path: Path) -> None:
    report = evaluation(seeded, tmp_path, provider="none").execute("ruleset", "1", activate=False)
    assert report.passed and report.activated is False, report.reasons
    assert [score.name for score in report.scores] == ["extraction_f1", "high_band_precision"]
    assert all(score.passed for score in report.scores)


def test_ruleset_draft_passing_is_activated_and_report_written(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    version = ruleset_draft(seeded, RulesetChanges(add=[ZIP]))
    report = evaluation(seeded, tmp_path, provider="none").execute("ruleset", version, True)
    assert report.passed and report.activated and report.reasons == []
    assert statuses(seeded, "entity_ruler_patterns", "ruleset_version") == [
        (1, "retired"), (2, "active"),
    ]  # fmt: skip
    files = list(tmp_path.glob("*-ruleset-2.json"))
    assert len(files) == 1
    assert EvalReport.model_validate_json(files[0].read_text()) == report


def test_ruleset_draft_failing_stays_draft_with_reasons(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    version = ruleset_draft(seeded, RulesetChanges(add=[EVERY_WORD]))
    report = evaluation(seeded, tmp_path, provider="none").execute("ruleset", version, True)
    assert report.passed is False and report.activated is False
    assert any(reason.startswith("extraction_f1") for reason in report.reasons)
    assert statuses(seeded, "entity_ruler_patterns", "ruleset_version") == [
        (1, "active"),
        (2, "draft"),
    ]
    failure = report.failures[0]
    assert failure["stage"] == "extraction" and failure["text"]
    assert failure["expected"] != failure["found"]


def test_prompt_draft_is_never_activated_on_stub_provider(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    prompt_id = prompt_draft(seeded)
    report = evaluation(seeded, tmp_path, GoldenClassifier(seeded)).execute(
        "prompt", prompt_id, activate=True
    )
    assert report.passed and report.activated is False
    assert "real model" in " ".join(report.reasons)
    assert rows(seeded, "select status from prompts where id = :i", i=prompt_id) == [("draft",)]


def test_prompt_draft_passing_on_a_real_provider_goes_live_through_a_new_ladder(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    prompt_id = prompt_draft(seeded)
    report = evaluation(seeded, tmp_path, GoldenClassifier(seeded), provider="anthropic").execute(
        "prompt", f"classify_v1:{2}", activate=True
    )
    assert report.passed and report.activated, report.reasons
    assert rows(seeded, "select version, status from prompts where name = 'classify_v1'"
                " order by version") == [(1, "retired"), (2, "active")]  # fmt: skip
    assert statuses(seeded, "escalation_tiers", "ladder_version") == [(1, "retired"), (2, "active")]
    used = rows(seeded, "select distinct prompt_id::text from escalation_tiers"
                " where ladder_version = 2 and prompt_id is not null")  # fmt: skip
    assert used == [(prompt_id,)]


def test_ladder_draft_is_scored_with_its_own_tiers(seeded: SqlUnitOfWork, tmp_path: Path) -> None:
    with seeded.begin() as tx:
        first = tx.config.active_ladder().tiers[:2]
        draft = tx.config.create_ladder_draft([NewTier(**t.model_dump()) for t in first], "test")
    classifier = GoldenClassifier(seeded)
    report = evaluation(seeded, tmp_path, classifier, provider="claude_cli").execute(
        "ladder", str(draft.version), activate=True
    )
    assert report.passed and report.activated
    assert report.versions["ladder"] == 2 and classifier.calls == 2  # 34 cases, batches of 20
    operations = next(score for score in report.scores if score.name == "operations")
    assert operations.details["resolved_at_tier"] == {"1": 1.0}


def test_gate_fails_if_golden_set_shrank_against_baseline(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    first = evaluation(seeded, tmp_path, provider="none").execute("ruleset", "1", activate=False)
    FileReportStore(tmp_path).save_baseline(first.model_copy(update={"golden_size": 999}))
    version = ruleset_draft(seeded, RulesetChanges(add=[ZIP]))
    report = evaluation(seeded, tmp_path, provider="none").execute("ruleset", version, True)
    assert report.passed is False and report.activated is False
    assert report.reasons == ["the golden set shrank: 56 cases, the baseline had 999"]


def test_judge_below_agreement_is_reported_but_not_counted(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    prompt_id = prompt_draft(seeded)
    run = evaluation(seeded, tmp_path, GoldenClassifier(seeded), RejectingJudge(), "anthropic")
    report = run.execute("prompt", prompt_id, activate=True)
    assert report.judge_agreement == 0.0 and report.judge_counted is False
    assert report.passed and report.activated
    assert len(report.judge_verdicts) == 34 and report.judge_verdicts[0]["passed"] is False
    assert any("not counted" in reason for reason in report.reasons)
    assert "judge_pass_rate" not in [s.name for s in report.scores if s.threshold is not None]


def test_a_trusted_judge_adds_a_gated_pass_rate(seeded: SqlUnitOfWork, tmp_path: Path) -> None:
    prompt_id = prompt_draft(seeded)
    run = evaluation(seeded, tmp_path, GoldenClassifier(seeded), StubJudge(), "anthropic")
    report = run.execute("prompt", prompt_id, activate=False)
    assert report.judge_agreement is not None and report.judge_agreement >= 0.9
    assert report.judge_counted
    judge_score = next(score for score in report.scores if score.name == "judge_pass_rate")
    assert judge_score.threshold == 0.8 and judge_score.passed and judge_score.value >= 0.9


def test_report_records_fingerprint_and_versions(seeded: SqlUnitOfWork, tmp_path: Path) -> None:
    run = evaluation(seeded, tmp_path, provider="none")
    report = run.execute("ruleset", "1", activate=False)
    assert report.golden_size == 56 and len(report.golden_fingerprint) == 64
    assert (report.kind, report.version, report.provider) == ("ruleset", "1", "none")
    assert report.versions == {"ruleset": 1, "ladder": 1, "prompts": {"classify_v1": 1}}
    assert run.execute("ruleset", "1", activate=False).golden_fingerprint == (
        report.golden_fingerprint
    )
    extra = GoldenCase(
        dataset="default", target_stage=Stage.CLASSIFICATION, text="Bolt Ltd grew.",
        expected={"token": "Bolt Ltd", "nlp_entity_type": "ORG", "classification": "COMPANY"},
    )  # fmt: skip
    with seeded.begin() as tx:
        tx.config.upsert_golden_cases([extra])
    changed = run.execute("ruleset", "1", activate=False)
    assert changed.golden_size == 57 and changed.golden_fingerprint != report.golden_fingerprint


def test_evaluation_calls_are_not_written_to_llm_calls(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    report = evaluation(seeded, tmp_path).execute("prompt", prompt_draft(seeded), activate=False)
    assert report.cost.input_tokens > 0
    for table in ("llm_calls", "llm_traces", "tokens", "runs", "jobs"):
        assert rows(seeded, f"select count(*) from {table}") == [(0,)]


def test_stub_classifier_fails_the_classification_threshold(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    report = evaluation(seeded, tmp_path).execute("prompt", prompt_draft(seeded), activate=True)
    accuracy = next(score for score in report.scores if score.name == "classification_accuracy")
    assert accuracy.value < 0.85 and report.passed is False and report.activated is False
    wrong = next(item for item in report.failures if item["stage"] == "classification")
    assert wrong["expected"] != wrong["predicted"] and wrong["token"] and wrong["text"]


def test_a_failed_llm_call_is_counted_and_the_cases_climb_the_ladder(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    classifier = GoldenClassifier(seeded, fail_first=1)
    report = evaluation(seeded, tmp_path, classifier, provider="anthropic").execute(
        "prompt", prompt_draft(seeded), activate=False
    )
    operations = next(score for score in report.scores if score.name == "operations")
    assert cast(float, operations.details["valid_output_rate"]) < 1.0
    resolved_at_tier = cast(dict[str, int], operations.details["resolved_at_tier"])
    assert resolved_at_tier["2"] > 0 and report.passed


def test_an_active_version_is_scored_but_never_activated_again(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    report = evaluation(seeded, tmp_path, provider="none").execute("ruleset", "1", activate=True)
    assert report.passed and report.activated is False
    assert report.reasons == ["ruleset 1 is active, not a draft: nothing to activate"]


@pytest.mark.parametrize(
    ("kind", "version"),
    [("ruleset", "99"), ("ladder", "99"), ("prompt", "classify_v1:99"), ("prompt", "nonsense"),
     ("prompt", "00000000-0000-0000-0000-000000000000"), ("ruleset", "two")],
)  # fmt: skip
def test_unknown_candidate_is_rejected(
    seeded: SqlUnitOfWork, tmp_path: Path, kind: str, version: str
) -> None:
    with pytest.raises(InvalidConfig):
        evaluation(seeded, tmp_path).execute(kind, version, activate=False)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_judge_prompt_draft_is_gated_on_judge_agreement(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    judge_id = prompt_draft(seeded, "judge_v1")
    weak = evaluation(seeded, tmp_path, GoldenClassifier(seeded), RejectingJudge(), "anthropic")
    assert weak.execute("prompt", judge_id, activate=True).activated is False
    good = evaluation(seeded, tmp_path, GoldenClassifier(seeded), StubJudge(), "anthropic")
    assert good.execute("prompt", judge_id, activate=True).activated
    assert rows(seeded, "select status from prompts where id = :i", i=judge_id) == [("active",)]
    assert statuses(seeded, "escalation_tiers", "ladder_version") == [(1, "active")]


def test_report_file_is_valid_json_with_no_absolute_paths(
    seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    report = evaluation(seeded, tmp_path, provider="none").execute("ruleset", "1", activate=False)
    stored = json.loads(FileReportStore(tmp_path).path_for(report).read_text())
    assert UUID(stored["id"]) == report.id and stored["created_at"].startswith("20")
    assert str(tmp_path) not in json.dumps(stored)
