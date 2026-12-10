"""Submitting a document through the use case: first run, same text, retry, full rerun."""

from docpipe.application.job_failure import FailJob
from docpipe.application.submission import SubmitAction, text_sha256
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
from docpipe.domain.enums import JobStatus, RunStatus, Stage, TokenStatus
from docpipe.domain.errors import LlmAuthError, LlmUnavailable
from tests.support.classification import SpyClassifier, respond
from tests.unit.application.conftest import HIGH, LEASE, LOW, World

TEXT = "John Smith works at Acme Corp."
PHRASES = {"John Smith": ("PERSON", LOW), "Acme Corp": ("ORG", HIGH)}


def unreachable(request: ClassificationRequest) -> ClassificationResponse:
    raise LlmUnavailable("503")


def bad_key(request: ClassificationRequest) -> ClassificationResponse:
    raise LlmAuthError("401")


def test_first_submission_creates_run_one_with_a_pending_extraction_job(world: World) -> None:
    result = world.submit(TEXT)
    assert result.action is SubmitAction.CREATE
    assert (result.run.run_number, result.run.status) == (1, RunStatus.PENDING)
    assert (result.run.total_tokens, result.run.processed_count, result.run.failed_count) == (
        None,
        0,
        0,
    )
    jobs = list(world.state.jobs.values())
    assert [(job.stage, job.status, job.attempts) for job in jobs] == [
        (Stage.EXTRACTION, JobStatus.PENDING, 0)
    ]
    assert world.state.documents["doc-1"].current_run_id == result.run.id


def test_run_records_the_hash_and_the_utf8_byte_size_of_the_text(world: World) -> None:
    text = "Zoë met José 🎉"
    run = world.submit(text).run
    assert run.text_sha256 == text_sha256(text)
    assert run.size_bytes == len(text.encode("utf-8")) and run.size_bytes > len(text)


def test_run_keeps_the_submitted_text_unchanged(world: World) -> None:
    text = "  Leading space.\r\n\fPage two\n"
    run = world.submit(text).run
    assert world.state.texts[run.id] == text


def test_run_pins_the_configuration_versions_active_at_submission(world: World) -> None:
    newer = world.use_ladder(batch_size=3)
    run = world.submit(TEXT).run
    assert (run.ruleset_version, run.ladder_version) == (1, newer.version)


def test_same_text_again_returns_the_same_run_and_queues_nothing(world: World) -> None:
    first = world.submit(TEXT)
    second = world.submit(TEXT)
    assert second.action is SubmitAction.RETURN and second.run == first.run
    assert len(world.state.runs) == 1 and len(world.state.jobs) == 1


def test_same_text_while_a_worker_holds_the_job_leaves_the_lease_alone(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    with world.uow.begin() as tx:
        tx.jobs.claim(job.id, "worker-1", world.clock.now(), LEASE)
    assert world.submit(TEXT).action is SubmitAction.RETURN
    after = world.job(Stage.EXTRACTION)
    assert (after.status, after.lease_owner, after.attempts) == (JobStatus.RUNNING, "worker-1", 1)


def test_changed_text_starts_run_two_and_supersedes_run_one(world: World) -> None:
    first = world.submit(TEXT).run
    result = world.submit(TEXT + " Changed.")
    assert result.action is SubmitAction.RERUN
    assert (result.run.run_number, result.run.status) == (2, RunStatus.PENDING)
    assert world.state.runs[first.id].status is RunStatus.SUPERSEDED
    assert world.state.documents["doc-1"].current_run_id == result.run.id
    assert world.state.texts[result.run.id] == TEXT + " Changed."


def test_rerun_cancels_the_old_runs_unfinished_jobs_and_queues_a_new_one(world: World) -> None:
    first = world.submit(TEXT).run
    world.clock.advance(5)
    second = world.submit("Other text.").run
    by_run = {job.run_id: job for job in world.state.jobs.values()}
    old, new = by_run[first.id], by_run[second.id]
    assert (old.status, old.ended_at, old.lease_owner) == (
        JobStatus.CANCELLED,
        world.clock.now(),
        None,
    )
    assert (new.stage, new.status) == (Stage.EXTRACTION, JobStatus.PENDING)


def test_rerun_keeps_finished_jobs_of_the_old_run_as_they_ended(world: World) -> None:
    world.extracted(TEXT, PHRASES)
    old_run = world.run()
    world.submit("Other text.")
    old_jobs = {j.stage: j.status for j in world.state.jobs.values() if j.run_id == old_run.id}
    assert old_jobs == {
        Stage.EXTRACTION: JobStatus.SUCCEEDED,
        Stage.CLASSIFICATION: JobStatus.CANCELLED,
    }


def test_rerun_deletes_the_old_runs_tokens_and_llm_calls(world: World) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier()).execute(job.id, "classifier")
    assert len(world.state.tokens) == 2 and len(world.state.calls) == 1
    world.submit("Other text.")
    assert world.state.tokens == {} and world.state.calls == {}


def test_force_reruns_even_when_the_text_is_identical(world: World) -> None:
    first = world.submit(TEXT).run
    result = world.submit(TEXT, force=True)
    assert result.action is SubmitAction.RERUN
    assert (result.run.run_number, result.run.text_sha256) == (2, first.text_sha256)
    assert result.run.id != first.id


def test_rerun_takes_the_newly_activated_ladder_but_a_plain_resubmit_does_not(
    world: World,
) -> None:
    first = world.submit(TEXT).run
    newer = world.use_ladder(batch_size=2)
    assert world.submit(TEXT).run.ladder_version == first.ladder_version
    assert world.submit(TEXT, force=True).run.ladder_version == newer.version


def test_documents_do_not_share_runs_or_run_numbers(world: World) -> None:
    world.submit(TEXT, "doc-1")
    other = world.submit(TEXT, "doc-2")
    world.submit("Changed.", "doc-1")
    assert other.action is SubmitAction.CREATE and other.run.run_number == 1
    assert world.run("doc-2").status is RunStatus.PENDING
    assert world.job(Stage.EXTRACTION, "doc-2").status is JobStatus.PENDING
    assert world.run("doc-1").run_number == 2


def test_resubmitting_after_a_failed_extraction_requeues_the_job_from_scratch(
    world: World,
) -> None:
    first = world.submit(TEXT).run
    job = world.job(Stage.EXTRACTION)
    FailJob(world.uow, world.clock, LEASE).execute(job.id, "worker-1", "model missing")
    assert world.run().status is RunStatus.FAILED
    result = world.submit(TEXT)
    assert result.action is SubmitAction.RETRY and result.run.id == first.id
    assert (result.run.status, result.run.completed_at) == (RunStatus.PENDING, None)
    retried = world.job(Stage.EXTRACTION)
    assert (retried.status, retried.attempts, retried.last_error, retried.ended_at) == (
        JobStatus.PENDING,
        0,
        None,
        None,
    )


def test_resubmitting_after_failed_tokens_requeues_only_those_tokens(world: World) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier(unreachable)).execute(job.id, "classifier")
    before = world.run()
    assert (before.status, before.processed_count, before.failed_count) == (
        RunStatus.COMPLETED,
        2,
        1,
    )
    result = world.submit(TEXT)
    assert result.action is SubmitAction.RETRY
    assert (result.run.status, result.run.completed_at) == (RunStatus.CLASSIFYING, None)
    assert (result.run.processed_count, result.run.failed_count) == (1, 0)
    john, acme = world.tokens()
    assert (john.status, john.tier) == (TokenStatus.PENDING, 1)
    assert (acme.status, acme.classified_at) == (TokenStatus.CLASSIFIED, before.completed_at)
    reopened = world.job(Stage.CLASSIFICATION)
    assert (reopened.status, reopened.attempts) == (JobStatus.PENDING, 0)
    assert world.job(Stage.EXTRACTION).status is JobStatus.SUCCEEDED


def test_retried_tokens_are_classified_on_the_next_pass_and_the_counts_add_up(
    world: World,
) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier(unreachable)).execute(job.id, "classifier")
    world.submit(TEXT)
    world.classification(SpyClassifier(respond)).execute(job.id, "classifier")
    run = world.run()
    assert (run.status, run.processed_count, run.failed_count, run.total_tokens) == (
        RunStatus.COMPLETED,
        2,
        0,
        2,
    )
    assert {token.status for token in world.tokens()} == {TokenStatus.CLASSIFIED}


def test_resubmitting_after_an_authentication_failure_requeues_classification(
    world: World,
) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier(bad_key)).execute(job.id, "classifier")
    assert world.run().status is RunStatus.FAILED
    result = world.submit(TEXT)
    assert result.action is SubmitAction.RETRY and result.run.status is RunStatus.CLASSIFYING
    requeued = world.job(Stage.CLASSIFICATION)
    assert (requeued.status, requeued.attempts, requeued.last_error) == (
        JobStatus.PENDING,
        0,
        None,
    )


def test_a_retry_that_cleared_every_failure_makes_the_next_submission_a_plain_return(
    world: World,
) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    FailJob(world.uow, world.clock, LEASE).execute(job.id, "worker-1", "boom")
    assert world.submit(TEXT).action is SubmitAction.RETRY
    assert world.submit(TEXT).action is SubmitAction.RETURN


def test_changed_text_after_a_failure_is_a_rerun_not_a_retry(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    FailJob(world.uow, world.clock, LEASE).execute(job.id, "worker-1", "boom")
    result = world.submit("New text.")
    assert result.action is SubmitAction.RERUN and result.run.run_number == 2
    failed = next(j for j in world.state.jobs.values() if j.id == job.id)
    assert failed.status is JobStatus.FAILED, "a failed job is finished, so it is not cancelled"
