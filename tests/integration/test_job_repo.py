"""The job queue on Postgres: claim, lease, heartbeat, finish."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from uuid import UUID

import pytest

from docpipe.application.submission import SubmitDocument
from docpipe.domain.enums import JobStatus, Stage
from docpipe.domain.errors import LeaseLost
from docpipe.domain.records import JobRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW
from tests.support.fakes import FakeClock

LEASE = 15


def later(seconds: float) -> datetime:
    return NOW + timedelta(seconds=seconds)


@pytest.fixture
def job_id(seeded: SqlUnitOfWork) -> UUID:
    run = SubmitDocument(seeded, FakeClock(NOW)).execute("doc-1", "Some text.").run
    with seeded.begin() as tx:
        return tx.jobs.for_run(run.id)[0].id


def claim(uow: SqlUnitOfWork, job_id: UUID, owner: str, at: datetime = NOW) -> JobRecord | None:
    with uow.begin() as tx:
        return tx.jobs.claim(job_id, owner, at, LEASE)


def get(uow: SqlUnitOfWork, job_id: UUID) -> JobRecord:
    with uow.begin() as tx:
        return tx.jobs.get(job_id)


def claimable(uow: SqlUnitOfWork, stage: Stage, at: datetime = NOW) -> list[UUID]:
    with uow.begin() as tx:
        return [job.id for job in tx.jobs.claimable(stage, at, 10)]


def test_pending_job_is_claimable(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    assert claimable(seeded, Stage.EXTRACTION) == [job_id]
    assert claimable(seeded, Stage.CLASSIFICATION) == []


def test_claim_sets_lease_owner_attempt_and_start(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    job = claim(seeded, job_id, "w1")
    assert job is not None
    assert job.status is JobStatus.RUNNING and job.lease_owner == "w1"
    assert job.lease_expires_at == later(LEASE)
    assert job.attempts == 1 and job.started_at == NOW and job.ended_at is None


def test_live_lease_is_not_claimable(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    assert claimable(seeded, Stage.EXTRACTION, later(LEASE - 1)) == []
    assert claim(seeded, job_id, "w2", later(LEASE - 1)) is None
    assert get(seeded, job_id).lease_owner == "w1"


def test_expired_lease_is_claimable_and_keeps_started_at(
    seeded: SqlUnitOfWork, job_id: UUID
) -> None:
    first = claim(seeded, job_id, "w1")
    assert claimable(seeded, Stage.EXTRACTION, later(LEASE + 1)) == [job_id]
    again = claim(seeded, job_id, "w2", later(LEASE + 1))
    assert first is not None and again is not None
    assert again.attempts == 2 and again.lease_owner == "w2"
    assert again.started_at == first.started_at == NOW
    assert again.lease_expires_at == later(2 * LEASE + 1)


def test_lease_exactly_at_expiry_is_still_held(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    assert claim(seeded, job_id, "w2", later(LEASE)) is None


def test_only_one_of_many_concurrent_claimers_wins(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    def attempt(index: int) -> JobRecord | None:
        return claim(seeded, job_id, f"w{index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [job for job in pool.map(attempt, range(8)) if job is not None]
    assert len(winners) == 1
    assert get(seeded, job_id).attempts == 1


def test_claimable_respects_limit_and_oldest_first(seeded: SqlUnitOfWork) -> None:
    clock = FakeClock(NOW)
    job_ids = []
    for index in range(4):
        run = SubmitDocument(seeded, clock).execute(f"doc-{index}", "Text.").run
        with seeded.begin() as tx:
            job_ids.append(tx.jobs.for_run(run.id)[0].id)
        clock.advance(1)
    with seeded.begin() as tx:
        found = [job.id for job in tx.jobs.claimable(Stage.EXTRACTION, later(10), 3)]
    assert found == job_ids[:3]


def test_heartbeat_extends_only_for_owner(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        assert tx.jobs.heartbeat(job_id, "w2", later(5), LEASE) is False
        assert tx.jobs.heartbeat(job_id, "w1", later(5), LEASE) is True
    assert get(seeded, job_id).lease_expires_at == later(5 + LEASE)


def test_heartbeat_fails_once_the_job_is_finished(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.succeed(job_id, later(2))
        assert tx.jobs.heartbeat(job_id, "w1", later(3), LEASE) is False


def test_assert_owned_passes_for_the_live_owner(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.assert_owned(job_id, "w1", later(1))


def test_assert_owned_raises_for_another_owner(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx, pytest.raises(LeaseLost):
        tx.jobs.assert_owned(job_id, "w2", later(1))


def test_assert_owned_raises_after_expiry(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx, pytest.raises(LeaseLost):
        tx.jobs.assert_owned(job_id, "w1", later(LEASE + 1))


def test_assert_owned_raises_after_cancel(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(tx.jobs.get(job_id).run_id, later(1))
    with seeded.begin() as tx, pytest.raises(LeaseLost):
        tx.jobs.assert_owned(job_id, "w1", later(2))


def test_assert_owned_raises_for_a_job_never_claimed(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    with seeded.begin() as tx, pytest.raises(LeaseLost):
        tx.jobs.assert_owned(job_id, "w1", NOW)


def test_succeed_sets_ended_at_and_clears_the_lease(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.succeed(job_id, later(7))
    job = get(seeded, job_id)
    assert job.status is JobStatus.SUCCEEDED and job.ended_at == later(7)
    assert job.lease_owner is None and job.lease_expires_at is None


def test_fail_records_the_error(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        tx.jobs.fail(job_id, later(3), "spaCy model missing")
    job = get(seeded, job_id)
    assert job.status is JobStatus.FAILED and job.last_error == "spaCy model missing"
    assert job.ended_at == later(3)


@pytest.mark.parametrize("finish", ["succeed", "fail", "cancel"])
def test_finished_jobs_cannot_be_claimed(seeded: SqlUnitOfWork, job_id: UUID, finish: str) -> None:
    claim(seeded, job_id, "w1")
    with seeded.begin() as tx:
        if finish == "succeed":
            tx.jobs.succeed(job_id, later(1))
        elif finish == "fail":
            tx.jobs.fail(job_id, later(1), "x")
        else:
            tx.jobs.cancel_unfinished(tx.jobs.get(job_id).run_id, later(1))
    assert claimable(seeded, Stage.EXTRACTION, later(100)) == []
    assert claim(seeded, job_id, "w2", later(100)) is None


def test_checkpoint_is_stored(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    assert get(seeded, job_id).checkpoint is None
    with seeded.begin() as tx:
        tx.jobs.set_checkpoint(job_id, 100_000)
    assert get(seeded, job_id).checkpoint == 100_000


def test_a_locked_job_is_skipped_not_waited_for(seeded: SqlUnitOfWork, job_id: UUID) -> None:
    with seeded.begin() as holder:
        assert [job.id for job in holder.jobs.claimable(Stage.EXTRACTION, NOW, 10)] == [job_id]
        assert claimable(seeded, Stage.EXTRACTION) == []
