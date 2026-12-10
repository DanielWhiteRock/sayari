"""The classification stage: rule labels, LLM tiers, escalation and completion."""

import pytest

from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
)
from docpipe.domain.enums import Category, JobStatus, NlpConfidence, RunStatus
from docpipe.domain.errors import LlmInvalidOutput
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.nlp.stub_extractor import StubExtractor
from tests.support.classification import (
    SpyClassifier,
    classify_with,
    job_of,
    numbered_text,
    prepare,
    respond,
    rows,
    run_of,
    use_ladder,
)
from tests.support.fakes import FakeClock

STORY = (
    "Opening remarks were brief.\n\n"
    "The contract was signed by Maria Lopez yesterday. Everyone applauded loudly.\n\n"
    "Closing remarks followed."
)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


class Banded:
    """Stub extraction with a chosen band for every entity."""

    def __init__(self, band: NlpConfidence) -> None:
        self._band = band

    def extract(self, piece: DocumentPart) -> list[ExtractedEntity]:
        found = StubExtractor().extract(piece)
        return [item.model_copy(update={"nlp_confidence": self._band}) for item in found]


def test_happy_path_classifies_everything_and_counts_match(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = prepare(seeded, clock, numbered_text(25))
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    after = run_of(seeded, run.id)
    final = rows(seeded, "select count(*) from tokens where status = 'classified'")[0][0]
    assert after.status is RunStatus.COMPLETED and after.completed_at is not None
    assert after.processed_count == after.total_tokens == final == 25
    assert after.failed_count == 0
    done = job_of(seeded, job.id)
    assert done.status is JobStatus.SUCCEEDED and done.ended_at is not None
    assert [len(request.tokens) for request in spy.requests] == [20, 5]


def test_tokens_store_category_confidence_reasoning_and_their_call(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    _, job = prepare(seeded, clock, numbered_text(3))
    classify_with(seeded, SpyClassifier(), clock).execute(job.id, "w1")
    stored = rows(
        seeded,
        "select classification, confidence, reasoning, tier, llm_call_id is not null,"
        " classified_at is not null from tokens",
    )
    assert set(stored) == {("PERSON", 0.95, "r", 1, True, True)}
    calls = rows(seeded, "select provider, model, tier, outcome, input_tokens from llm_calls")
    assert calls == [("spy", "claude-haiku-5-5", 1, "ok", 100)]
    assert rows(seeded, "select count(*) from llm_traces")[0][0] == 1


def test_high_band_tokens_make_no_llm_call(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    body = "Acme paid 500 to Maria Lopez."
    run, job = prepare(seeded, clock, body, Banded(NlpConfidence.HIGH))
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert spy.requests == []
    stored = rows(
        seeded,
        "select text, classification, tier, confidence, reasoning, llm_call_id from tokens"
        " order by char_start",
    )
    assert stored == [
        ("Acme", "PERSON", 0, 1.0, "Matched entity ruler pattern.", None),
        ("500", "CARDINAL", 0, 1.0, "Matched entity ruler pattern.", None),
        ("Maria Lopez", "PERSON", 0, 1.0, "Matched entity ruler pattern.", None),
    ]
    assert run_of(seeded, run.id).processed_count == 3


def test_request_carries_the_tier_model_prompt_and_sentence_context(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    _, job = prepare(seeded, clock, STORY)
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    request = spy.requests[0]
    maria = next(item for item in request.tokens if item.text == "Maria Lopez")
    assert request.model == "claude-haiku-5-5" and "Categories:" in request.prompt_template
    assert maria.context == "The contract was signed by Maria Lopez yesterday."
    assert maria.nlp_entity_type == "PERSON"


def test_low_confidence_escalates_with_wider_context(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = prepare(seeded, clock, STORY)

    def unsure_until_the_big_model(request: ClassificationRequest) -> ClassificationResponse:
        return respond(request, confidence=0.9 if request.model == "claude-opus-5-5" else 0.5)

    spy = SpyClassifier(unsure_until_the_big_model)
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    seen = [
        (request.model, item.context)
        for request in spy.requests
        for item in request.tokens
        if item.text == "Maria Lopez"
    ]
    assert [model for model, _ in seen] == ["claude-haiku-5-5"] * 2 + ["claude-opus-5-5"]
    sentence, paragraph, section = (context for _, context in seen)
    assert sentence == "The contract was signed by Maria Lopez yesterday."
    assert paragraph == sentence + " Everyone applauded loudly."
    assert "Opening remarks" in section and "Closing remarks" in section
    assert set(rows(seeded, "select status, tier from tokens")) == {("classified", 3)}
    assert rows(seeded, "select tier, count(*) from llm_calls group by tier order by tier") == [
        (1, 1), (2, 1), (3, 1),
    ]  # fmt: skip
    assert run_of(seeded, run.id).processed_count == run.total_tokens


def test_review_band_tokens_start_with_paragraph_context(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    _, job = prepare(seeded, clock, STORY, Banded(NlpConfidence.REVIEW))
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    maria = next(item for item in spy.requests[0].tokens if item.text == "Maria Lopez")
    assert maria.context.endswith("Everyone applauded loudly.")
    assert rows(seeded, "select distinct tier from llm_calls") == [(2,)]


def test_past_top_tier_needs_review_with_the_top_tiers_best_answer(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = prepare(seeded, clock, numbered_text(4))
    spy = SpyClassifier(lambda request: respond(request, confidence=0.1))
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert len(spy.requests) == 3
    stored = set(rows(seeded, "select status, classification, tier, confidence from tokens"))
    assert stored == {("needs_review", "PERSON", 3, 0.1)}, "a person reviews the best guess"
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.COMPLETED
    assert (after.processed_count, after.failed_count) == (4, 0)


def test_threshold_is_inclusive_and_mixed_batches_split(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    _, job = prepare(seeded, clock, numbered_text(2))

    def first_sure_second_not(request: ClassificationRequest) -> ClassificationResponse:
        answer = respond(request, confidence=0.80)
        if len(request.tokens) == 2:
            weak = answer.results[1].model_copy(update={"confidence": 0.79})
            return answer.model_copy(update={"results": [answer.results[0], weak]})
        return answer

    classify_with(seeded, SpyClassifier(first_sure_second_not), clock).execute(job.id, "w1")
    assert rows(seeded, "select status, tier from tokens order by char_start") == [
        ("classified", 1), ("classified", 2),
    ]  # fmt: skip


def test_wrong_token_ids_update_nothing_and_escalate(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = prepare(seeded, clock, numbered_text(3))

    def invalid_on_small_tiers(request: ClassificationRequest) -> ClassificationResponse:
        if request.model == "claude-haiku-5-5":
            raise LlmInvalidOutput("answer has 1 missing and 1 unknown token_ids")
        return respond(request, category=Category.CARDINAL)

    spy = SpyClassifier(invalid_on_small_tiers)
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert len(spy.requests) == 5
    assert set(rows(seeded, "select status, classification, tier from tokens")) == {
        ("classified", "CARDINAL", 3)
    }
    outcomes = rows(seeded, "select tier, outcome from llm_calls order by created_at, tier")
    assert [item for item in outcomes if item[1] == "invalid_output"] == [
        (1, "invalid_output"), (1, "invalid_output"), (2, "invalid_output"), (2, "invalid_output"),
    ]  # fmt: skip
    assert run_of(seeded, run.id).failed_count == 0


def test_zero_tokens_completes_immediately(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    run, job = prepare(seeded, clock, "nothing to see here.")
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    after = run_of(seeded, run.id)
    assert spy.requests == [] and after.status is RunStatus.COMPLETED
    assert (after.total_tokens, after.processed_count) == (0, 0)


def test_uses_ladder_version_pinned_on_the_run(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    _, job = prepare(seeded, clock, numbered_text(25))
    use_ladder(seeded, batch_size=3)
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert [len(request.tokens) for request in spy.requests] == [20, 5]
    assert {request.model for request in spy.requests} == {"claude-haiku-5-5"}


def test_two_documents_do_not_touch_each_others_tokens(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    first_run, first_job = prepare(seeded, clock, numbered_text(5), document_id="doc-1")
    second_run, _ = prepare(seeded, clock, numbered_text(7), document_id="doc-2")
    classify_with(seeded, SpyClassifier(), clock).execute(first_job.id, "w1")
    assert run_of(seeded, first_run.id).processed_count == 5
    second = run_of(seeded, second_run.id)
    assert second.processed_count == 0 and second.status is RunStatus.CLASSIFYING
