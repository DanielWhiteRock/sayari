"""A job's life outside the happy path: failure, requeue, reopen, cancel."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, NoResultFound

from docpipe.domain.enums import JobStatus, Stage
from docpipe.domain.records import JobRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_job
from tests.support.db_extra import LEASE, claim, claimable, get_job, job_of, later, submit

STATUSES = [status.value for status in JobStatus]


@pytest.fixture
def run_id(seeded: SqlUnitOfWork) -> UUID:
    return submit(seeded).id


@pytest.fixture
def job_id(seeded: SqlUnitOfWork, run_id: UUID) -> UUID:
    return job_of(seeded, run_id).id


def job_in(uow: SqlUnitOfWork, status: str, stage: str = "classification") -> JobRecord:
    """A job put directly into a status, as a crash or an earlier attempt would leave it."""
    run = submit(uow, f"doc-{uuid4()}")
    held = status == "running"
    done = status in ("succeeded", "failed", "cancelled")
    with uow.begin() as tx:
        added = add_job(
            tx.connection,
            run.id,
            stage,
            status=status,
            attempts=0 if status == "pending" else 2,
            checkpoint=700,
            lease_owner="w1" if held else None,
            lease_expires_at=later(LEASE) if held else None,
            started_at=None if status == "pending" else later(1),
            ended_at=later(9) if done else None,
            last_error="boom" if status == "failed" else None,
        )
        return tx.jobs.get(added)


def test_a_new_job_is_pending_with_no_attempts_lease_or_timestamps_but_its_creation(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        job = tx.jobs.create(run_id, Stage.CLASSIFICATION, later(3))
        assert tx.jobs.get(job.id) == job
    assert (job.run_id, job.stage, job.status) == (run_id, Stage.CLASSIFICATION, JobStatus.PENDING)
    assert (job.attempts, job.checkpoint, job.last_error) == (0, None, None)
    assert (job.lease_owner, job.lease_expires_at) == (None, None)
    assert (job.created_at, job.started_at, job.ended_at) == (later(3), None, None)


def test_a_second_job_for_the_same_stage_of_a_run_is_refused(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with pytest.raises(IntegrityError, match="uq_jobs_run_stage"), seeded.begin() as tx:
        tx.jobs.create(run_id, Stage.EXTRACTION, later(1))
    with seeded.begin() as tx:
        assert len(tx.jobs.for_run(run_id)) == 1


def test_a_job_needs_an_existing_run(seeded: SqlUnitOfWork) -> None:
    with pytest.raises(IntegrityError), seeded.begin() as tx:
        tx.jobs.create(uuid4(), Stage.EXTRACTION, NOW)


def test_reading_an_unknown_job_raises(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx, pytest.raises(NoResultFound):
        tx.jobs.get(uuid4())


def test_jobs_of_a_run_are_listed_in_creation_order_and_only_for_that_run(
    seeded: SqlUnitOfWork, run_id: UUID, job_id: UUID
) -> None:
    other_run = submit(seeded, "doc-2").id
    with seeded.begin() as tx:
        classification = tx.jobs.create(run_id, Stage.CLASSIFICATION, later(30))
        assert [job.id for job in tx.jobs.for_run(run_id)] == [job_id, classification.id]
        assert [job.stage for job in tx.jobs.for_run(other_run)] == [Stage.EXTRACTION]
        assert tx.jobs.for_run(uuid4()) == []


def test_failing_releases_the_lease_and_keeps_the_attempt_count_and_start_time(
    seeded: SqlUnitOfWork, job_id: UUID
) -> None:
    claim(seeded, job_id, "w1")
    claim(seeded, job_id, "w2", later(LEASE + 1))
    with seeded.begin() as tx:
        tx.jobs.fail(job_id, later(40), "gave up after 2 attempts")
    job = get_job(seeded, job_id)
    assert (job.status, job.last_error) == (JobStatus.FAILED, "gave up after 2 attempts")
    assert (job.lease_owner, job.lease_expires_at) == (None, None)
    assert (job.attempts, job.started_at, job.ended_at) == (2, NOW, later(40))


def test_a_failed_job_goes_back_in_the_queue_with_a_clean_slate_but_its_checkpoint(
    seeded: SqlUnitOfWork, run_id: UUID, job_id: UUID
) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.set_checkpoint(job_id, 12_345)
        tx.jobs.fail(job_id, later(5), "spaCy crashed")
        assert tx.jobs.reset_failed(run_id) == 1
    job = get_job(seeded, job_id)
    assert (job.status, job.attempts, job.last_error) == (JobStatus.PENDING, 0, None)
    assert (job.lease_owner, job.lease_expires_at, job.ended_at) == (None, None, None)
    assert job.checkpoint == 12_345, "the retry resumes where the failed attempt stopped"
    assert claimable(seeded, later(6)) == [job_id]


def test_the_first_claim_after_a_requeue_is_attempt_one_again(
    seeded: SqlUnitOfWork, run_id: UUID, job_id: UUID
) -> None:
    claim(seeded, job_id, "w1")
    claim(seeded, job_id, "w2", later(LEASE + 1))
    with seeded.begin() as tx:
        tx.jobs.fail(job_id, later(40), "boom")
        tx.jobs.reset_failed(run_id)
    again = claim(seeded, job_id, "w3", later(50))
    assert again is not None
    assert (again.attempts, again.lease_owner, again.status) == (1, "w3", JobStatus.RUNNING)
    assert again.started_at == NOW, "the stage started when it was first picked up"
    assert again.lease_expires_at == later(50 + LEASE)


def test_succeeding_on_a_retry_clears_the_earlier_error(
    seeded: SqlUnitOfWork, run_id: UUID, job_id: UUID
) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.fail(job_id, later(5), "boom")
        tx.jobs.reset_failed(run_id)
    claim(seeded, job_id, "w1", later(6))
    with seeded.begin() as tx:
        tx.jobs.succeed(job_id, later(8))
    job = get_job(seeded, job_id)
    assert (job.status, job.last_error, job.ended_at) == (JobStatus.SUCCEEDED, None, later(8))


@pytest.mark.parametrize("status", [s for s in STATUSES if s != "failed"])
def test_requeueing_failed_jobs_leaves_jobs_in_any_other_state_untouched(
    seeded: SqlUnitOfWork, status: str
) -> None:
    before = job_in(seeded, status)
    with seeded.begin() as tx:
        assert tx.jobs.reset_failed(before.run_id) == 0
    assert get_job(seeded, before.id) == before


def test_requeueing_failed_jobs_is_limited_to_the_given_run(seeded: SqlUnitOfWork) -> None:
    mine, theirs = job_in(seeded, "failed"), job_in(seeded, "failed")
    with seeded.begin() as tx:
        assert tx.jobs.reset_failed(mine.run_id) == 1
    assert get_job(seeded, mine.id).status is JobStatus.PENDING
    assert get_job(seeded, theirs.id) == theirs


def test_requeueing_counts_every_failed_job_of_the_run(seeded: SqlUnitOfWork) -> None:
    classification = job_in(seeded, "failed")
    extraction = job_of(seeded, classification.run_id)
    with seeded.begin() as tx:
        tx.jobs.claim(extraction.id, "w1", NOW, LEASE)
        tx.jobs.fail(extraction.id, later(1), "boom")
        assert tx.jobs.reset_failed(classification.run_id) == 2
        assert {job.status for job in tx.jobs.for_run(classification.run_id)} == {JobStatus.PENDING}


def test_reopening_a_succeeded_job_queues_it_again_from_attempt_zero(
    seeded: SqlUnitOfWork,
) -> None:
    done = job_in(seeded, "succeeded")
    with seeded.begin() as tx:
        assert tx.jobs.reopen(done.run_id, Stage.CLASSIFICATION) is True
    job = get_job(seeded, done.id)
    assert (job.status, job.attempts, job.ended_at) == (JobStatus.PENDING, 0, None)
    assert claimable(seeded, later(20), Stage.CLASSIFICATION) == [done.id]


@pytest.mark.parametrize("status", [s for s in STATUSES if s != "succeeded"])
def test_only_a_succeeded_job_can_be_reopened(seeded: SqlUnitOfWork, status: str) -> None:
    before = job_in(seeded, status)
    with seeded.begin() as tx:
        assert tx.jobs.reopen(before.run_id, Stage.CLASSIFICATION) is False
    assert get_job(seeded, before.id) == before


def test_reopening_touches_only_the_named_stage_of_the_named_run(seeded: SqlUnitOfWork) -> None:
    mine, theirs = job_in(seeded, "succeeded"), job_in(seeded, "succeeded")
    extraction = job_of(seeded, mine.run_id)
    claim(seeded, extraction.id, "w1")
    with seeded.begin() as tx:
        tx.jobs.succeed(extraction.id, later(1))
        assert tx.jobs.reopen(mine.run_id, Stage.CLASSIFICATION) is True
        assert tx.jobs.reopen(uuid4(), Stage.CLASSIFICATION) is False
    assert get_job(seeded, extraction.id).status is JobStatus.SUCCEEDED
    assert get_job(seeded, theirs.id) == theirs


@pytest.mark.parametrize(
    "status,expected",
    [
        ("pending", JobStatus.CANCELLED),
        ("running", JobStatus.CANCELLED),
        ("succeeded", JobStatus.SUCCEEDED),
        ("failed", JobStatus.FAILED),
        ("cancelled", JobStatus.CANCELLED),
    ],
)
def test_cancelling_stops_unfinished_jobs_and_keeps_finished_ones_as_they_ended(
    seeded: SqlUnitOfWork, status: str, expected: JobStatus
) -> None:
    before = job_in(seeded, status)
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(before.run_id, later(77))
    after = get_job(seeded, before.id)
    assert after.status is expected and after.lease_owner is None
    if status in ("pending", "running"):
        assert after.ended_at == later(77)
        assert (after.attempts, after.checkpoint) == (before.attempts, before.checkpoint)
    else:
        assert after == before


def test_cancelling_covers_every_unfinished_job_of_the_run_and_no_other_run(
    seeded: SqlUnitOfWork,
) -> None:
    mine, theirs = job_in(seeded, "running"), job_in(seeded, "running")
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(mine.run_id, later(5))
        assert {job.status for job in tx.jobs.for_run(mine.run_id)} == {JobStatus.CANCELLED}
        assert {job.status for job in tx.jobs.for_run(theirs.run_id)} == {
            JobStatus.PENDING,
            JobStatus.RUNNING,
        }


def test_a_cancelled_job_never_returns_to_the_queue(seeded: SqlUnitOfWork) -> None:
    cancelled = job_in(seeded, "running")
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(cancelled.run_id, later(5))
        assert tx.jobs.reset_failed(cancelled.run_id) == 0
        assert tx.jobs.reopen(cancelled.run_id, Stage.CLASSIFICATION) is False
    for stage in Stage:
        assert claimable(seeded, later(10_000), stage) == []
    assert claim(seeded, cancelled.id, "w2", later(10_000)) is None


def test_a_checkpoint_can_be_moved_forward_repeatedly(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    for offset in (100_000, 200_000, 0):
        with seeded.begin() as tx:
            tx.jobs.set_checkpoint(job_id, offset)
        assert get_job(seeded, job_id).checkpoint == offset
    assert get_job(seeded, job_id).status is JobStatus.RUNNING


def test_deleting_a_run_removes_its_jobs(seeded: SqlUnitOfWork, run_id: UUID, job_id: UUID) -> None:
    with seeded.begin() as tx:
        tx.connection.execute(text("update documents set current_run_id = null"))
        tx.connection.execute(text("delete from runs where id = :id"), {"id": run_id})
        assert tx.jobs.for_run(run_id) == []
        with pytest.raises(NoResultFound):
            tx.jobs.get(job_id)
