"""Classification under failure: kills, reruns, exhausted budgets and bad credentials."""

from uuid import UUID

import pytest

from docpipe.application.submission import SubmitAction, SubmitDocument
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
from docpipe.domain.enums import JobStatus, RunStatus
from docpipe.domain.errors import LlmAuthError, LlmTimeout
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.classification import (
    LEASE,
    MAX_ATTEMPTS,
    RETRY_BUDGET,
    Boom,
    SpyClassifier,
    classify_with,
    exploding_after,
    job_of,
    numbered_text,
    prepare,
    respond,
    rows,
    run_of,
    use_ladder,
)
from tests.support.fakes import FakeClock, RecordingSleeper


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def classified_ids(uow: SqlUnitOfWork) -> set[UUID]:
    return {row[0] for row in rows(uow, "select id from tokens where status = 'classified'")}  # type: ignore[misc]


def test_kill_after_30_of_100_resumes_with_only_the_remaining_70(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    use_ladder(seeded, batch_size=10)
    run, job = prepare(seeded, clock, numbered_text(100))
    with pytest.raises(Boom):
        classify_with(seeded, exploding_after(3), clock).execute(job.id, "w1")
    first_30 = classified_ids(seeded)
    midway = run_of(seeded, run.id)
    assert len(first_30) == 30 and midway.processed_count == 30
    assert midway.status is RunStatus.CLASSIFYING and midway.total_tokens == 100
    clock.advance(LEASE + 1)
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w2")
    assert spy.requested_token_ids.isdisjoint(first_30) and len(spy.requested_token_ids) == 70
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.COMPLETED and after.processed_count == 100
    assert job_of(seeded, job.id).attempts == 2
    assert rows(seeded, "select count(*) from llm_calls")[0][0] == 10


def test_live_lease_blocks_a_second_worker(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    use_ladder(seeded, batch_size=10)
    _, job = prepare(seeded, clock, numbered_text(30))
    with pytest.raises(Boom):
        classify_with(seeded, exploding_after(1), clock).execute(job.id, "w1")
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w2")
    assert spy.requests == [] and job_of(seeded, job.id).lease_owner == "w1"


def test_call_is_recorded_even_when_results_were_not_saved(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    _, job = prepare(seeded, clock, numbered_text(5))
    stage = classify_with(seeded, SpyClassifier(), clock)

    def die_before_saving(*_: object, **__: object) -> dict[str, int]:
        raise Boom

    stage._apply_results = die_before_saving  # type: ignore[method-assign]
    with pytest.raises(Boom):
        stage.execute(job.id, "w1")
    assert rows(seeded, "select outcome from llm_calls") == [("ok",)]
    assert rows(seeded, "select count(*) from llm_traces")[0][0] == 1
    assert set(rows(seeded, "select status from tokens")) == {("pending",)}
    clock.advance(LEASE + 1)
    classify_with(seeded, SpyClassifier(), clock).execute(job.id, "w2")
    assert set(rows(seeded, "select status from tokens")) == {("classified",)}
    assert rows(seeded, "select count(*) from llm_calls")[0][0] == 2


def test_duplicate_result_cannot_overwrite_a_final_token(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = prepare(seeded, clock, numbered_text(4))
    spy = SpyClassifier()

    def someone_else_finishes_one_first(request: ClassificationRequest) -> ClassificationResponse:
        with seeded.begin() as tx:
            tx.connection.exec_driver_sql(
                "update tokens set status = 'classified', classification = 'MONEY',"
                " confidence = 1 where id = %s",
                (request.tokens[0].token_id,),
            )
            tx.runs.add_progress(run.id, 1, 0)
        return respond(request)

    spy.behaviour = someone_else_finishes_one_first
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    kinds = rows(seeded, "select classification, count(*) from tokens group by 1 order by 1")
    assert kinds == [("MONEY", 1), ("PERSON", 3)]
    assert run_of(seeded, run.id).processed_count == 4


def test_retry_budget_spent_marks_tokens_failed_and_job_still_succeeds(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    use_ladder(seeded, batch_size=10)
    run, job = prepare(seeded, clock, numbered_text(20))
    spy = SpyClassifier()

    def first_batch_times_out(request: ClassificationRequest) -> ClassificationResponse:
        if len(spy.requests) <= RETRY_BUDGET:
            raise LlmTimeout("slow")
        return respond(request)

    spy.behaviour = first_batch_times_out
    sleeper = RecordingSleeper()
    classify_with(seeded, spy, clock, sleeper).execute(job.id, "w1")
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.COMPLETED
    assert (after.processed_count, after.failed_count, after.total_tokens) == (20, 10, 20)
    assert job_of(seeded, job.id).status is JobStatus.SUCCEEDED
    assert rows(seeded, "select status, count(*) from tokens group by 1 order by 1") == [
        ("classified", 10), ("failed", 10),
    ]  # fmt: skip
    assert rows(seeded, "select outcome, count(*) from llm_calls group by 1 order by 1") == [
        ("ok", 1), ("timeout", RETRY_BUDGET),
    ]  # fmt: skip
    assert sleeper.slept == [1.0, 2.0]


def test_posting_again_retries_only_the_failed_tokens(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    use_ladder(seeded, batch_size=10)
    body = numbered_text(20)
    run, job = prepare(seeded, clock, body)
    spy = SpyClassifier()

    def first_batch_fails(request: ClassificationRequest) -> ClassificationResponse:
        if len(spy.requests) <= RETRY_BUDGET:
            raise LlmTimeout("slow")
        return respond(request)

    spy.behaviour = first_batch_fails
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    done_before = classified_ids(seeded)
    again = SubmitDocument(seeded, clock).execute("doc-1", body)
    assert again.action is SubmitAction.RETRY and again.run.id == run.id
    retry_spy = SpyClassifier()
    classify_with(seeded, retry_spy, clock).execute(job.id, "w2")
    assert len(retry_spy.requested_token_ids) == 10
    assert retry_spy.requested_token_ids.isdisjoint(done_before)
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.COMPLETED
    assert (after.processed_count, after.failed_count) == (20, 0)


def test_auth_error_fails_job_once_with_key_message(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = prepare(seeded, clock, numbered_text(50))

    def unauthorised(request: ClassificationRequest) -> ClassificationResponse:
        raise LlmAuthError("401 invalid x-api-key")

    spy = SpyClassifier(unauthorised)
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert len(spy.requests) == 1
    failed = job_of(seeded, job.id)
    assert failed.status is JobStatus.FAILED
    assert failed.last_error == "LLM authentication failed: check ANTHROPIC_API_KEY"
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.FAILED and after.processed_count == 0
    assert set(rows(seeded, "select status from tokens")) == {("pending",)}
    assert rows(seeded, "select outcome, error from llm_calls") == [
        ("error", "401 invalid x-api-key")
    ]


def test_superseded_run_stops_the_worker_without_writing(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    use_ladder(seeded, batch_size=10)
    old_run, job = prepare(seeded, clock, numbered_text(30))
    spy = SpyClassifier()

    def rerun_during_second_call(request: ClassificationRequest) -> ClassificationResponse:
        if len(spy.requests) == 2:
            SubmitDocument(seeded, clock).execute("doc-1", "A completely new text 42.")
        return respond(request)

    spy.behaviour = rerun_during_second_call
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert len(spy.requests) == 2
    assert rows(seeded, "select count(*) from tokens where run_id = :r", r=old_run.id) == [(0,)]
    assert rows(seeded, "select count(*) from llm_calls") == [(0,)]
    assert run_of(seeded, old_run.id).status is RunStatus.SUPERSEDED
    assert job_of(seeded, job.id).status is JobStatus.CANCELLED


def test_cancelled_job_does_nothing(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    run, job = prepare(seeded, clock, numbered_text(5))
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(run.id, clock.now())
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert spy.requests == [] and run_of(seeded, run.id).processed_count == 0


def test_attempt_limit_fails_job_and_run(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    run, job = prepare(seeded, clock, numbered_text(5))
    with seeded.begin() as tx:
        tx.connection.exec_driver_sql(
            "update jobs set attempts = %s where id = %s", (MAX_ATTEMPTS, job.id)
        )
    spy = SpyClassifier()
    classify_with(seeded, spy, clock).execute(job.id, "w1")
    assert spy.requests == [] and job_of(seeded, job.id).status is JobStatus.FAILED
    assert run_of(seeded, run.id).status is RunStatus.FAILED
