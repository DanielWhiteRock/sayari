"""The evaluate-and-activate use case with every port replaced by an in-memory stand-in.

`tests/integration/test_evaluate_and_activate.py` runs it against Postgres, spaCy and the
seeded golden set. Here the golden set is four cases, so each number in the report can be
predicted, and the paths a real run rarely takes (a judge call that fails, a draft that
goes live while it is being scored) can be forced.
"""

from collections.abc import Callable

from docpipe.application.evaluation.evaluate import EvaluateAndActivate
from docpipe.application.evaluation.judge import Judge
from docpipe.domain.config_models import PromptVersion, Ruleset
from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
    LlmUsage,
    TokenClassification,
    TokenToClassify,
)
from docpipe.domain.enums import Category, ContextScope, NlpConfidence, PromptKind
from docpipe.domain.errors import LlmTimeout
from docpipe.domain.evaluation import EvalReport, Judgement, JudgeVerdict, Thresholds
from docpipe.domain.ports import Classifier, Extractor
from tests.support.evaluation import classification_case, entity, extraction_case
from tests.support.fakes import FakeClock
from tests.unit.evaluation.test_candidate import (
    ACTIVE,
    DRAFT,
    MemoryConfig,
    MemoryUnitOfWork,
    prompt,
)

CALL = LlmUsage(input_tokens=100, output_tokens=20, latency_ms=30)
JUDGE_CALL = LlmUsage(input_tokens=9, output_tokens=1, latency_ms=2)
HIGH = NlpConfidence.HIGH


class Reports:
    def __init__(self, baseline: EvalReport | None = None) -> None:
        self.saved: list[EvalReport] = []
        self._baseline = baseline

    def save(self, report: EvalReport) -> None:
        self.saved.append(report)

    def baseline(self) -> EvalReport | None:
        return self._baseline


class FindsWords:
    """Finds the words at the given positions of every text, as `high` people."""

    def __init__(self, positions: list[int]) -> None:
        self.positions = positions

    def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
        return [entity(position, band=HIGH) for position in self.positions]


class Labels:
    """Calls everything a company, with the given confidence."""

    def __init__(self, category: Category = Category.COMPANY) -> None:
        self.category = category
        self.calls = 0

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        self.calls += 1
        results = [
            TokenClassification(
                token_id=item.token_id, classification=self.category, confidence=0.95,
                reasoning="r",
            )
            for item in request.tokens
        ]  # fmt: skip
        return ClassificationResponse(results=results, usage=CALL, raw_request={}, raw_response={})


class ScriptedJudge:
    """Passes or fails by rule; fails with a timeout for the tokens named."""

    def __init__(self, passes: Callable[[TokenClassification], bool], broken: str = "") -> None:
        self.passes, self.broken = passes, broken
        self.seen: list[str] = []

    def judge(self, token: TokenToClassify, result: TokenClassification) -> Judgement:
        self.seen.append(token.text)
        if token.text == self.broken:
            raise LlmTimeout("judge timed out", usage=JUDGE_CALL)
        passed = self.passes(result)
        verdict = JudgeVerdict(passed=passed, score=5 if passed else 1, rationale="x")
        return Judgement(verdict=verdict, usage=JUDGE_CALL)


class WholeText:
    def build(self, source_text: str, char_start: int, char_end: int, scope: ContextScope) -> str:
        return source_text


def config_with_golden() -> MemoryConfig:
    config = MemoryConfig()
    config.golden = [
        extraction_case([0, 1]),
        classification_case("Acme", "ORG", "COMPANY"),
        classification_case("Bolt", "ORG", "COMPANY"),
        classification_case("Paris", "GPE", "GPE"),
    ]
    return config


def thresholds(**changes: object) -> Thresholds:
    values: dict[str, object] = {
        "extraction_f1": 0.8, "classification_accuracy": 0.6, "high_band_precision": 0.98,
        "judge_min_agreement": 0.8, "judge_min_pass_rate": 0.8, "judge_max_cases": 60,
    }  # fmt: skip
    return Thresholds.model_validate({**values, **changes})


def unused(*_: object) -> Classifier:
    raise AssertionError("this evaluation must not need it")


def evaluation(
    config: MemoryConfig,
    reports: Reports,
    extractor: Extractor | None = None,
    classifier: Classifier | None = None,
    judge: Judge | None = None,
    provider: str = "anthropic",
    bars: Thresholds | None = None,
) -> EvaluateAndActivate:
    def extractor_for(ruleset: Ruleset) -> Extractor:
        assert extractor is not None, "this evaluation must not extract"
        return extractor

    def judge_for(prompt: PromptVersion) -> Judge:
        assert judge is not None, "this evaluation must not build a judge"
        return judge

    return EvaluateAndActivate(
        uow=MemoryUnitOfWork(config).as_port(),
        extractor_for=extractor_for,
        classifier_for=(lambda: classifier) if classifier else unused,
        judge_for=judge_for,
        context=WholeText(),
        reports=reports,
        thresholds=bars or thresholds(),
        provider=provider,
        clock=FakeClock(),
    )


def test_a_ruleset_draft_that_finds_everything_goes_live_without_any_llm() -> None:
    config, reports = config_with_golden(), Reports()
    config.add_ruleset()
    run = evaluation(config, reports, extractor=FindsWords([0, 1]), provider="stub")
    report = run.execute("ruleset", "2", activate=True)
    assert [(s.name, s.value, s.passed) for s in report.scores] == [
        ("extraction_f1", 1.0, True),
        ("high_band_precision", 1.0, True),
    ]
    assert report.passed and report.activated and report.reasons == []
    assert config.ruleset_states == {1: "retired", 2: "active"}
    assert reports.saved == [report], "the report returned is the report stored"
    assert report.cost == LlmUsage(input_tokens=0, output_tokens=0, latency_ms=0)
    assert (report.judge_agreement, report.judge_counted, report.judge_verdicts) == (
        None,
        False,
        [],
    )


def test_a_ruleset_draft_under_the_bar_stays_a_draft_and_its_report_is_still_stored() -> None:
    config, reports = config_with_golden(), Reports()
    config.add_ruleset()
    run = evaluation(config, reports, extractor=FindsWords([0, 7]), provider="stub")
    report = run.execute("ruleset", "2", activate=True)
    # found 1 of 2 and 1 false `high` find: F1 = 2 / 4, high-band precision = 1 / 2
    assert report.reasons == [
        "extraction_f1 0.500 is below the threshold 0.800",
        "high_band_precision 0.500 is below the threshold 0.980",
    ]
    assert not report.passed and not report.activated
    assert config.ruleset_states == {1: ACTIVE, 2: DRAFT} and reports.saved == [report]
    assert [failure["stage"] for failure in report.failures] == ["extraction"]


def test_scoring_without_asking_to_activate_changes_nothing() -> None:
    config, reports = config_with_golden(), Reports()
    config.add_ruleset()
    run = evaluation(config, reports, extractor=FindsWords([0, 1]))
    report = run.execute("ruleset", "2", activate=False)
    assert report.passed and report.activated is False and report.reasons == []
    assert config.ruleset_states == {1: ACTIVE, 2: DRAFT}


def test_the_report_says_what_was_scored_when_and_on_how_many_cases() -> None:
    config, reports = config_with_golden(), Reports()
    report = evaluation(config, reports, extractor=FindsWords([0, 1])).execute(
        "ruleset", "1", False
    )
    assert (report.kind, report.version, report.provider, report.dataset) == (
        "ruleset", "1", "anthropic", "default",
    )  # fmt: skip
    assert report.golden_size == 4, "extraction and classification cases together"
    assert report.created_at == FakeClock().now() and len(report.golden_fingerprint) == 64
    again = evaluation(config, reports, extractor=FindsWords([0, 1])).execute("ruleset", "1", False)
    assert again.id != report.id and again.golden_fingerprint == report.golden_fingerprint


def test_a_prompt_draft_is_scored_on_the_classification_cases_with_its_cost() -> None:
    config, reports = config_with_golden(), Reports()
    draft = config.add_prompt("classify_v1")
    classifier = Labels()
    report = evaluation(config, reports, classifier=classifier).execute(
        "prompt", str(draft.id), True
    )
    accuracy, operations = report.scores
    assert (accuracy.name, accuracy.value) == ("classification_accuracy", 2 / 3)
    assert operations.details["llm_calls"] == classifier.calls == 1
    assert report.cost == CALL and report.passed and report.activated
    assert [failure["token"] for failure in report.failures] == ["Paris"]
    assert config.prompts[draft.id].status is ACTIVE


def with_judge(config: MemoryConfig) -> PromptVersion:
    judge = prompt("judge_v1", 1, ACTIVE, PromptKind.JUDGE)
    config.prompts[judge.id] = judge
    return judge


def test_a_judge_call_that_fails_is_left_out_and_still_paid_for() -> None:
    config, reports = config_with_golden(), Reports()
    with_judge(config)
    judge = ScriptedJudge(lambda result: True, broken="Bolt")
    run = evaluation(config, reports, classifier=Labels(), judge=judge)
    report = run.execute("ladder", "1", activate=False)
    assert sorted(judge.seen) == ["Acme", "Bolt", "Paris"]
    assert sorted(str(row["token"]) for row in report.judge_verdicts) == ["Acme", "Paris"]
    assert report.cost.input_tokens == CALL.input_tokens + 3 * JUDGE_CALL.input_tokens
    assert report.judge_agreement == 0.5, "it passed the right Acme and the wrong Paris"


def test_the_judge_is_shown_no_more_cases_than_the_configured_limit() -> None:
    config, reports = config_with_golden(), Reports()
    with_judge(config)
    judge = ScriptedJudge(lambda result: True)
    run = evaluation(
        config, reports, classifier=Labels(), judge=judge, bars=thresholds(judge_max_cases=2)
    )
    report = run.execute("ladder", "1", activate=False)
    assert len(judge.seen) == 2 and len(report.judge_verdicts) == 2
    judge_score = report.scores[-1]
    assert judge_score.name == "judge_pass_rate" and judge_score.details["verdicts"] == 2


def test_a_trusted_judge_that_rejects_the_answers_holds_the_draft_back() -> None:
    """All three labels are wrong and the judge fails all three: it agrees with the golden
    set (1.0), so its pass rate (0.0) counts, even though accuracy alone would pass."""
    config, reports = config_with_golden(), Reports()
    with_judge(config)
    run = evaluation(
        config, reports, classifier=Labels(Category.PERSON),
        judge=ScriptedJudge(lambda result: False), bars=thresholds(classification_accuracy=0.0),
    )  # fmt: skip
    report = run.execute("ladder", "1", activate=True)
    assert (report.judge_agreement, report.judge_counted) == (1.0, True)
    assert report.reasons == ["judge_pass_rate 0.000 is below the threshold 0.800"]
    assert report.passed is False and report.activated is False


def test_an_untrusted_judge_is_reported_but_cannot_hold_the_draft_back() -> None:
    """The judge passes three wrong labels: agreement 0.0, so its verdicts are shown only."""
    config, reports = config_with_golden(), Reports()
    with_judge(config)
    config.create_ladder_draft(list(config.ladders[1].tiers), "test")
    run = evaluation(
        config, reports, classifier=Labels(Category.PERSON),
        judge=ScriptedJudge(lambda result: True), bars=thresholds(classification_accuracy=0.0),
    )  # fmt: skip
    report = run.execute("ladder", "2", activate=True)
    judge_score = next(score for score in report.scores if score.name == "judge_pass_rate")
    assert (judge_score.value, judge_score.threshold, judge_score.passed) == (1.0, None, True)
    assert (report.judge_agreement, report.judge_counted) == (0.0, False)
    assert report.passed and report.activated
    assert len(report.reasons) == 1 and "not counted" in report.reasons[0]


def test_without_a_judge_prompt_no_judge_is_built_and_no_judge_score_is_reported() -> None:
    config, reports = config_with_golden(), Reports()
    report = evaluation(config, reports, classifier=Labels()).execute("ladder", "1", False)
    assert [score.name for score in report.scores] == ["classification_accuracy", "operations"]
    assert report.judge_agreement is None and report.judge_verdicts == []


def test_a_draft_that_went_live_while_it_was_being_scored_is_not_activated_twice() -> None:
    config, reports = config_with_golden(), Reports()
    config.add_ruleset()

    class ActivatesMeanwhile(FindsWords):
        def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
            if config.ruleset_states[2] is DRAFT:
                config.activate_ruleset(2)  # another evaluation finished first
            return super().extract(part)

    run = evaluation(config, reports, extractor=ActivatesMeanwhile([0, 1]))
    report = run.execute("ruleset", "2", activate=True)
    assert report.passed and report.activated is False
    assert report.reasons == ["ruleset 2 is active, not a draft: nothing to activate"]


def test_a_smaller_golden_set_than_the_baselines_holds_back_an_otherwise_perfect_draft() -> None:
    config = config_with_golden()
    config.add_ruleset()
    first = evaluation(config, Reports(), extractor=FindsWords([0, 1])).execute(
        "ruleset", "2", False
    )
    baseline = first.model_copy(update={"golden_size": 5})
    run = evaluation(config, Reports(baseline), extractor=FindsWords([0, 1]))
    report = run.execute("ruleset", "2", activate=True)
    assert report.reasons == ["the golden set shrank: 4 cases, the baseline had 5"]
    assert report.activated is False and config.ruleset_states[2] is DRAFT
