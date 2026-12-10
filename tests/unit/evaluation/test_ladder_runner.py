"""Golden classification cases climbing the escalation ladder, as tokens do in production."""

from collections.abc import Callable
from uuid import uuid4

import pytest

from docpipe.application.evaluation.runner import (
    NO_USAGE,
    LadderRun,
    LadderRunner,
    add_usage,
    run_extraction_cases,
)
from docpipe.domain.config_models import GoldenCase, Ladder, Tier
from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
    LlmUsage,
    TokenClassification,
)
from docpipe.domain.enums import Category, ContextScope
from docpipe.domain.errors import LlmInvalidOutput, LlmTimeout
from tests.support.evaluation import classification_case, entity, extraction_case

USAGE = LlmUsage(input_tokens=100, output_tokens=20, latency_ms=30)
Answer = Callable[[ClassificationRequest], ClassificationResponse]


def tier(level: int, threshold: float, batch_size: int = 10) -> Tier:
    scopes = [
        ContextScope.NONE,
        ContextScope.SENTENCE,
        ContextScope.PARAGRAPH,
        ContextScope.SECTION,
    ]
    return Tier(
        level=level,
        model=None if level == 0 else f"model-{level}",
        prompt_id=None if level == 0 else uuid4(),
        context_scope=scopes[level],
        accept_threshold=threshold,
        batch_size=batch_size,
    )


def ladder(*thresholds: float, batch_size: int = 10) -> Ladder:
    tiers = [tier(0, 1.0), *(tier(n, t, batch_size) for n, t in enumerate(thresholds, start=1))]
    return Ladder(version=1, tiers=tiers)


TEMPLATES = {1: "template one", 2: "template two", 3: "template three"}


def respond(
    request: ClassificationRequest, confidence: float = 0.95, label: Category = Category.COMPANY
) -> ClassificationResponse:
    results = [
        TokenClassification(
            token_id=item.token_id, classification=label, confidence=confidence, reasoning="r"
        )
        for item in request.tokens
    ]
    return ClassificationResponse(results=results, usage=USAGE, raw_request={}, raw_response={})


def by_model(**confidence: float) -> Answer:
    """Answer with the confidence given for the tier's model, e.g. `model_1=0.5`."""
    return lambda request: respond(request, confidence[request.model.replace("-", "_")])


class Scripted:
    def __init__(self, answer: Answer = respond) -> None:
        self.answer = answer
        self.requests: list[ClassificationRequest] = []

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        self.requests.append(request)
        return self.answer(request)


class ScopeContext:
    """Shows which scope and which characters the runner asked a context for."""

    def build(self, source_text: str, char_start: int, char_end: int, scope: ContextScope) -> str:
        return f"{scope.value}|{source_text[char_start:char_end]}|{source_text}"


def cases(count: int) -> list[GoldenCase]:
    return [classification_case(f"Firm{n}", "ORG", "COMPANY") for n in range(count)]


def run(classifier: Scripted, golden: list[GoldenCase], steps: Ladder) -> LadderRun:
    return LadderRunner(classifier, ScopeContext()).run(golden, steps, TEMPLATES)


def test_confident_answers_settle_every_case_at_the_first_llm_tier() -> None:
    classifier = Scripted()
    result = run(classifier, cases(3), ladder(0.8, 0.8))
    assert [(o.tier, o.predicted, o.correct) for o in result.outcomes] == [
        (1, Category.COMPANY, True)
    ] * 3
    assert (result.calls, result.failed_calls, result.usage) == (1, 0, USAGE)
    assert [request.model for request in classifier.requests] == ["model-1"]


def test_cases_are_asked_in_batches_of_the_tiers_size() -> None:
    classifier = Scripted()
    result = run(classifier, cases(5), ladder(0.8, batch_size=2))
    assert [len(request.tokens) for request in classifier.requests] == [2, 2, 1]
    assert result.calls == 3 and len(result.outcomes) == 5
    assert result.usage == LlmUsage(input_tokens=300, output_tokens=60, latency_ms=90)


def test_the_token_asked_is_the_golden_token_with_the_tiers_context() -> None:
    case = classification_case("Acme", "ORG", "COMPANY", text="Later Acme bought Acme Labs.")
    classifier = Scripted()
    run(classifier, [case], ladder(0.8))
    (asked,) = classifier.requests[0].tokens
    assert (asked.text, asked.nlp_entity_type) == ("Acme", "ORG")
    assert asked.context == "sentence|Acme|Later Acme bought Acme Labs."
    assert classifier.requests[0].prompt_template == "template one"


def test_an_unsure_answer_climbs_to_the_next_tier_with_that_tiers_settings() -> None:
    classifier = Scripted(by_model(model_1=0.5, model_2=0.9))
    result = run(classifier, cases(2), ladder(0.8, 0.8, 0.7))
    assert [(o.tier, o.predicted) for o in result.outcomes] == [(2, Category.COMPANY)] * 2
    first, second = classifier.requests
    assert (second.model, second.prompt_template) == ("model-2", "template two")
    assert [t.token_id for t in second.tokens] == [t.token_id for t in first.tokens]
    assert all(token.context.startswith("paragraph|") for token in second.tokens)
    assert result.calls == 2


def test_only_the_unsure_tokens_of_a_batch_climb() -> None:
    def answer(request: ClassificationRequest) -> ClassificationResponse:
        response = respond(request)
        if request.model != "model-1":
            return response
        shaky = response.results[1].model_copy(update={"confidence": 0.3})
        return response.model_copy(update={"results": [response.results[0], shaky]})

    classifier = Scripted(answer)
    result = run(classifier, cases(2), ladder(0.8, 0.8))
    assert sorted(o.tier for o in result.outcomes) == [1, 2]
    assert [t.text for t in classifier.requests[1].tokens] == ["Firm1"]


@pytest.mark.parametrize(("confidence", "tier_reached"), [(0.8, 1), (0.7999, 2), (1.0, 1)])
def test_an_answer_exactly_at_the_threshold_is_accepted(
    confidence: float, tier_reached: int
) -> None:
    classifier = Scripted(by_model(model_1=confidence, model_2=0.99))
    (outcome,) = run(classifier, cases(1), ladder(0.8, 0.8)).outcomes
    assert outcome.tier == tier_reached and outcome.predicted is Category.COMPANY


def test_an_answer_no_tier_accepts_is_unknown_but_the_last_answer_is_kept() -> None:
    classifier = Scripted(lambda request: respond(request, 0.4))
    (outcome,) = run(classifier, cases(1), ladder(0.8, 0.8, 0.7)).outcomes
    assert (outcome.tier, outcome.predicted, outcome.correct) == (3, Category.UNKNOWN, False)
    assert outcome.result is not None and outcome.result.classification is Category.COMPANY
    assert [request.model for request in classifier.requests] == ["model-1", "model-2", "model-3"]


def test_a_confident_wrong_answer_is_accepted_and_scored_as_wrong() -> None:
    classifier = Scripted(lambda request: respond(request, 0.99, Category.PERSON))
    (outcome,) = run(classifier, cases(1), ladder(0.8)).outcomes
    assert (outcome.predicted, outcome.expected, outcome.correct) == (
        Category.PERSON,
        Category.COMPANY,
        False,
    )


def test_a_failed_call_is_counted_its_cost_kept_and_its_cases_climb() -> None:
    spent = LlmUsage(input_tokens=7, output_tokens=1, latency_ms=2)

    def answer(request: ClassificationRequest) -> ClassificationResponse:
        if request.model == "model-1":
            raise LlmInvalidOutput("bad", usage=spent)
        return respond(request)

    result = run(Scripted(answer), cases(2), ladder(0.8, 0.8))
    assert (result.calls, result.failed_calls) == (2, 1)
    assert result.usage == add_usage(spent, USAGE)
    assert [(o.tier, o.correct) for o in result.outcomes] == [(2, True), (2, True)]


def test_a_case_whose_every_call_failed_ends_unknown_with_no_answer() -> None:
    def answer(request: ClassificationRequest) -> ClassificationResponse:
        raise LlmTimeout("slow")

    result = run(Scripted(answer), cases(1), ladder(0.8, 0.8))
    (outcome,) = result.outcomes
    assert (outcome.tier, outcome.predicted, outcome.result) == (2, Category.UNKNOWN, None)
    assert (result.calls, result.failed_calls, result.usage) == (2, 2, NO_USAGE)


def test_an_answer_from_a_lower_tier_is_forgotten_when_the_next_call_fails() -> None:
    def answer(request: ClassificationRequest) -> ClassificationResponse:
        if request.model == "model-2":
            raise LlmTimeout("slow")
        return respond(request, 0.2)

    (outcome,) = run(Scripted(answer), cases(1), ladder(0.8, 0.8)).outcomes
    assert outcome.result is None, "the outcome shows the top tier's answer, and there was none"


def test_a_token_the_answer_leaves_out_is_treated_as_unanswered() -> None:
    def answer(request: ClassificationRequest) -> ClassificationResponse:
        response = respond(request)
        return response.model_copy(update={"results": response.results[:1]})

    result = run(Scripted(answer), cases(2), ladder(0.8))
    assert sorted(o.predicted.value for o in result.outcomes) == ["COMPANY", "UNKNOWN"]


def test_an_error_that_is_not_an_llm_failure_is_not_swallowed() -> None:
    def answer(request: ClassificationRequest) -> ClassificationResponse:
        raise KeyError("a bug in the adapter")

    with pytest.raises(KeyError):
        run(Scripted(answer), cases(1), ladder(0.8))


def test_a_ladder_with_no_llm_tier_and_an_empty_golden_set_make_no_calls() -> None:
    classifier = Scripted()
    assert run(classifier, cases(3), ladder()).outcomes == []
    empty = run(classifier, [], ladder(0.8))
    assert (empty.outcomes, empty.calls, empty.usage) == ([], 0, NO_USAGE)
    assert classifier.requests == []


def test_each_case_is_extracted_as_a_document_of_its_own_from_offset_zero() -> None:
    class Recording:
        def __init__(self) -> None:
            self.parts: list[DocumentPart] = []

        def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
            self.parts.append(part)
            return [entity(len(self.parts))]

    golden = [extraction_case([0]), extraction_case([1, 2]), extraction_case([])]
    extractor = Recording()
    outputs = run_extraction_cases(golden, extractor)
    assert [[found.text for found in output] for output in outputs] == [
        ["Bravo"], ["Carol"], ["Delta"],
    ]  # fmt: skip
    assert [part.text for part in extractor.parts] == [case.text for case in golden]
    assert {(p.base_offset, p.first_page, p.first_sentence) for p in extractor.parts} == {(0, 1, 1)}


def test_adding_usage_sums_each_field_and_ignores_a_missing_one() -> None:
    other = LlmUsage(input_tokens=1, output_tokens=2, latency_ms=3)
    assert add_usage(USAGE, other) == LlmUsage(input_tokens=101, output_tokens=22, latency_ms=33)
    assert add_usage(USAGE, None) == USAGE and add_usage(NO_USAGE, NO_USAGE) == NO_USAGE
