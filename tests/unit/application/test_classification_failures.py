"""Classification when things go wrong: unreachable models, bad answers, lost leases, crashes."""

from uuid import UUID

import pytest

from docpipe.application.classification import AUTH_FAILED
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse, LlmUsage
from docpipe.domain.enums import Category, JobStatus, LlmOutcome, RunStatus, Stage, TokenStatus
from docpipe.domain.errors import (
    LlmAuthError,
    LlmInvalidOutput,
    LlmRateLimited,
    LlmRefused,
    LlmTimeout,
    LlmUnavailable,
)
from tests.support.classification import Boom, SpyClassifier, exploding_after, respond
from tests.unit.application.conftest import HIGH, LEASE, LOW, MAX_ATTEMPTS, Phrases, World

TEXT = "Ann ran. Bea sat. Cal ate. Dee hid."
NAMES: Phrases = {name: ("PERSON", LOW) for name in ("Ann", "Bea", "Cal", "Dee")}
ANN: Phrases = {"Ann": ("PERSON", LOW)}


def scripted(*steps: Exception | None) -> SpyClassifier:
    """Raises each scripted error in turn; None, and everything after the script, answers."""
    spy = SpyClassifier()
    script = list(steps)

    def behaviour(request: ClassificationRequest) -> ClassificationResponse:
        step = script.pop(0) if script else None
        if step is not None:
            raise step
        return respond(request)

    spy.behaviour = behaviour
    return spy


def run(world: World, spy: SpyClassifier, phrases: Phrases = NAMES, owner: str = "w1") -> None:
    job = world.extracted(TEXT, phrases)
    world.classification(spy).execute(job.id, owner)


def outcomes(world: World) -> list[LlmOutcome]:
    return [item.call.outcome for item in world.state.calls.values()]


def statuses(world: World) -> list[TokenStatus]:
    return [token.status for token in world.tokens()]


def test_an_unreachable_model_fails_the_batch_after_the_retry_budget(world: World) -> None:
    spy = scripted(*[LlmUnavailable("503")] * 9)
    run(world, spy, ANN)
    (token,) = world.tokens()
    assert len(spy.requests) == 3 and world.sleeper.slept == [1.0, 2.0]
    assert (token.status, token.tier, token.classification) == (TokenStatus.FAILED, 1, None)
    assert outcomes(world) == [LlmOutcome.ERROR] * 3


def test_failed_tokens_count_as_processed_and_failed_and_the_run_still_completes(
    world: World,
) -> None:
    world.use_ladder(batch_size=3)
    run(world, scripted(None, *[LlmTimeout("slow")] * 3))
    assert statuses(world) == [TokenStatus.CLASSIFIED] * 3 + [TokenStatus.FAILED]
    finished = world.run()
    assert (finished.status, finished.processed_count, finished.failed_count) == (
        RunStatus.COMPLETED,
        4,
        1,
    )
    assert world.job(Stage.CLASSIFICATION).status is JobStatus.SUCCEEDED


def test_a_failed_try_that_sent_nothing_is_recorded_naming_its_tokens(world: World) -> None:
    run(world, scripted(LlmTimeout("read timed out")), ANN)
    (token,) = world.tokens()
    first, second = world.state.calls.values()
    assert (first.call.outcome, first.call.error) == (LlmOutcome.TIMEOUT, "read timed out")
    assert (first.call.input_tokens, first.call.output_tokens, first.call.latency_ms) == (0, 0, 0)
    assert first.request == {"model": "model-1", "token_ids": [str(token.id)]}
    assert first.response == {"error": "read timed out"}
    assert second.call.outcome is LlmOutcome.OK
    assert token.llm_call_id == second.call.id and world.sleeper.slept == [1.0]


def test_a_rate_limit_waits_as_long_as_the_server_asked(world: World) -> None:
    run(world, scripted(LlmRateLimited("429", retry_after=12.5)), ANN)
    assert world.sleeper.slept == [12.5]
    assert outcomes(world) == [LlmOutcome.RATE_LIMITED, LlmOutcome.OK]
    assert statuses(world) == [TokenStatus.CLASSIFIED]


def test_two_invalid_answers_move_the_batch_up_a_tier_instead_of_failing_it(
    world: World,
) -> None:
    spy = scripted(LlmInvalidOutput("not json"), LlmInvalidOutput("still not json"))
    run(world, spy, ANN)
    (token,) = world.tokens()
    assert [request.model for request in spy.requests] == ["model-1", "model-1", "model-2"]
    assert outcomes(world) == [LlmOutcome.INVALID_OUTPUT, LlmOutcome.INVALID_OUTPUT, LlmOutcome.OK]
    assert (token.status, token.tier) == (TokenStatus.CLASSIFIED, 2)
    assert world.run().failed_count == 0 and world.sleeper.slept == []


def test_an_invalid_answers_usage_and_raw_exchange_are_kept_in_its_call_row(
    world: World,
) -> None:
    usage = LlmUsage(input_tokens=77, output_tokens=5, latency_ms=410)
    error = LlmInvalidOutput(
        "bad", raw_request={"sent": 1}, raw_response={"text": "oops"}, usage=usage
    )
    run(world, scripted(error), ANN)
    first = next(iter(world.state.calls.values()))
    assert (first.request, first.response) == ({"sent": 1}, {"text": "oops"})
    assert (first.call.input_tokens, first.call.output_tokens, first.call.latency_ms) == (
        77,
        5,
        410,
    )


def test_a_refusal_is_not_retried_and_the_batch_climbs(world: World) -> None:
    spy = scripted(LlmRefused("cannot help"))
    run(world, spy, ANN)
    assert [request.model for request in spy.requests] == ["model-1", "model-2"]
    assert outcomes(world) == [LlmOutcome.REFUSED, LlmOutcome.OK]
    assert world.tokens()[0].tier == 2


def test_a_refusal_at_the_top_tier_sends_the_tokens_to_review(world: World) -> None:
    world.use_ladder(thresholds=(0.8,))
    run(world, scripted(LlmRefused("cannot help")), ANN)
    (token,) = world.tokens()
    (call_id,) = world.state.calls
    assert (token.status, token.classification, token.llm_call_id) == (
        TokenStatus.NEEDS_REVIEW,
        Category.UNKNOWN,
        call_id,
    )
    assert world.run().status is RunStatus.COMPLETED and world.run().failed_count == 0


def test_wrong_credentials_fail_the_job_and_run_and_leave_the_tokens_pending(
    world: World,
) -> None:
    spy = scripted(LlmAuthError("401 invalid x-api-key"))
    run(world, spy, {**NAMES, "Acme": ("ORG", HIGH)})
    job, finished = world.job(Stage.CLASSIFICATION), world.run()
    assert len(spy.requests) == 1 and world.sleeper.slept == []
    assert (job.status, job.last_error, job.lease_owner) == (JobStatus.FAILED, AUTH_FAILED, None)
    assert (finished.status, finished.completed_at) == (RunStatus.FAILED, world.clock.now())
    assert statuses(world) == [TokenStatus.PENDING] * 4
    assert (finished.processed_count, finished.failed_count) == (0, 0)
    assert outcomes(world) == [LlmOutcome.ERROR]


def test_the_failure_reason_never_contains_the_providers_message(world: World) -> None:
    run(world, scripted(LlmAuthError("key sk-ant-secret rejected")), ANN)
    assert "sk-ant" not in (world.job(Stage.CLASSIFICATION).last_error or "")


def test_a_job_another_worker_holds_is_left_alone(world: World) -> None:
    job = world.extracted(TEXT, NAMES)
    with world.uow.begin() as tx:
        tx.jobs.claim(job.id, "other", world.clock.now(), LEASE)
    spy = SpyClassifier()
    world.classification(spy).execute(job.id, "w1")
    assert spy.requests == [] and statuses(world) == [TokenStatus.PENDING] * 4
    assert world.job(Stage.CLASSIFICATION).lease_owner == "other"


def test_a_worker_whose_lease_ran_out_during_the_call_stores_nothing(world: World) -> None:
    def slow(request: ClassificationRequest) -> ClassificationResponse:
        world.clock.advance(LEASE + 1)
        return respond(request)

    run(world, SpyClassifier(slow))
    job = world.job(Stage.CLASSIFICATION)
    assert statuses(world) == [TokenStatus.PENDING] * 4 and world.state.calls == {}
    assert (job.status, job.lease_owner) == (JobStatus.RUNNING, "w1")
    assert world.run().status is RunStatus.CLASSIFYING and world.run().processed_count == 0


def test_the_next_worker_finishes_what_the_late_one_could_not_store(world: World) -> None:
    def slow(request: ClassificationRequest) -> ClassificationResponse:
        world.clock.advance(LEASE + 1)
        return respond(request)

    run(world, SpyClassifier(slow), owner="w1")
    world.classification(SpyClassifier()).execute(world.job(Stage.CLASSIFICATION).id, "w2")
    job = world.job(Stage.CLASSIFICATION)
    assert statuses(world) == [TokenStatus.CLASSIFIED] * 4
    assert (job.status, job.attempts) == (JobStatus.SUCCEEDED, 2)
    assert world.run().processed_count == 4


def test_every_batch_extends_the_lease_so_a_long_job_keeps_it(world: World) -> None:
    world.use_ladder(batch_size=1)

    def steady(request: ClassificationRequest) -> ClassificationResponse:
        world.clock.advance(LEASE - 1)
        return respond(request)

    spy = SpyClassifier(steady)
    run(world, spy)
    assert len(spy.requests) == 4
    assert world.job(Stage.CLASSIFICATION).status is JobStatus.SUCCEEDED


def test_a_run_superseded_during_the_call_is_dropped_quietly(world: World) -> None:
    def resubmits(request: ClassificationRequest) -> ClassificationResponse:
        world.submit("A different text.")
        return respond(request)

    job = world.extracted(TEXT, NAMES)
    old_run = world.run()
    world.classification(SpyClassifier(resubmits)).execute(job.id, "w1")
    assert world.state.jobs[job.id].status is JobStatus.CANCELLED
    assert world.state.runs[old_run.id].status is RunStatus.SUPERSEDED
    assert world.state.tokens == {} and world.state.calls == {}
    assert world.run().run_number == 2 and world.run().status is RunStatus.PENDING


def crashed_after_first_batch(world: World) -> list[UUID]:
    """Two of four tokens stored, then the worker dies; returns the ids already asked."""
    world.use_ladder(batch_size=2)
    spy = exploding_after(1)
    with pytest.raises(Boom):
        run(world, spy)
    return [item.token_id for item in spy.requests[0].tokens]


def test_a_crash_keeps_the_batches_already_stored(world: World) -> None:
    crashed_after_first_batch(world)
    assert statuses(world) == [TokenStatus.CLASSIFIED] * 2 + [TokenStatus.PENDING] * 2
    assert world.run().processed_count == 2 and len(world.state.calls) == 1
    assert world.job(Stage.CLASSIFICATION).status is JobStatus.RUNNING


def test_recovery_asks_only_for_the_tokens_still_pending_and_counts_each_once(
    world: World,
) -> None:
    already_asked = crashed_after_first_batch(world)
    world.clock.advance(LEASE + 1)
    second = SpyClassifier()
    world.classification(second).execute(world.job(Stage.CLASSIFICATION).id, "w2")
    assert [[t.text for t in r.tokens] for r in second.requests] == [["Cal", "Dee"]]
    assert second.requested_token_ids.isdisjoint(already_asked)
    finished = world.run()
    assert (finished.status, finished.processed_count, finished.total_tokens) == (
        RunStatus.COMPLETED,
        4,
        4,
    )


def test_after_the_allowed_attempts_a_crashing_job_is_failed_with_the_reason(
    world: World,
) -> None:
    job = world.extracted(TEXT, ANN)
    for _ in range(MAX_ATTEMPTS):
        with pytest.raises(Boom):
            world.classification(exploding_after(0)).execute(job.id, "w1")
        world.clock.advance(LEASE + 1)
    last = SpyClassifier()
    world.classification(last).execute(job.id, "w1")
    failed = world.job(Stage.CLASSIFICATION)
    assert last.requests == []
    assert (failed.status, failed.last_error) == (JobStatus.FAILED, "gave up after 3 attempts")
    assert (world.run().status, world.run().completed_at) == (RunStatus.FAILED, world.clock.now())
    assert statuses(world) == [TokenStatus.PENDING]
