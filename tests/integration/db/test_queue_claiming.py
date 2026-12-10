"""The queue under contention: several workers and connections, each job to one of them."""

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest

from docpipe.domain.enums import JobStatus, Stage
from docpipe.domain.errors import LeaseLost
from docpipe.domain.records import JobRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW
from tests.support.db_extra import LEASE, claim, claimable, get_job, later, submit_jobs

EXPIRED = later(LEASE + 1)


@pytest.fixture
def jobs(seeded: SqlUnitOfWork) -> list[UUID]:
    """Three pending extraction jobs, oldest first."""
    return submit_jobs(seeded, 3)


def test_two_open_transactions_are_offered_different_jobs(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    with seeded.begin() as first, seeded.begin() as second:
        mine = first.jobs.claimable(Stage.EXTRACTION, later(10), 1)
        theirs = second.jobs.claimable(Stage.EXTRACTION, later(10), 1)
    assert [mine[0].id, theirs[0].id] == jobs[:2]


def test_a_transaction_holding_some_jobs_leaves_only_the_rest_to_others(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    with seeded.begin() as holder:
        held = [job.id for job in holder.jobs.claimable(Stage.EXTRACTION, later(10), 2)]
        assert held == jobs[:2]
        assert claimable(seeded, later(10)) == jobs[2:]


def test_jobs_looked_at_but_not_claimed_are_offered_again_once_the_transaction_ends(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    with seeded.begin() as browsing:
        browsing.jobs.claimable(Stage.EXTRACTION, later(10), 10)
    assert claimable(seeded, later(10)) == jobs
    assert all(get_job(seeded, job_id).attempts == 0 for job_id in jobs)


def test_an_uncommitted_claim_hides_the_job_from_another_connection(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    with seeded.begin() as claiming:
        assert claiming.jobs.claim(jobs[0], "w1", later(10), LEASE) is not None
        assert claimable(seeded, later(10)) == jobs[1:]
    assert claimable(seeded, later(10)) == jobs[1:]


def test_a_claim_that_is_rolled_back_leaves_the_job_pending_and_unattempted(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    with pytest.raises(RuntimeError, match="worker crashed"), seeded.begin() as tx:
        assert tx.jobs.claim(jobs[0], "w1", NOW, LEASE) is not None
        raise RuntimeError("worker crashed")
    job = get_job(seeded, jobs[0])
    assert (job.status, job.attempts, job.lease_owner) == (JobStatus.PENDING, 0, None)
    assert job.started_at is None and job.lease_expires_at is None
    assert claimable(seeded, later(10)) == jobs


def test_workers_draining_the_queue_concurrently_claim_every_job_exactly_once(
    seeded: SqlUnitOfWork,
) -> None:
    job_ids = submit_jobs(seeded, 12)

    def drain(owner: str) -> list[UUID]:
        taken: list[UUID] = []
        while True:
            with seeded.begin() as tx:
                offered = tx.jobs.claimable(Stage.EXTRACTION, later(60), 1)
                if not offered:
                    return taken
                claimed = tx.jobs.claim(offered[0].id, owner, later(60), LEASE)
                assert claimed is not None, "a job offered under a row lock must be claimable"
                taken.append(claimed.id)

    owners = [f"w{index}" for index in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        taken_by = dict(zip(owners, pool.map(drain, owners), strict=True))

    all_taken = [job_id for taken in taken_by.values() for job_id in taken]
    assert sorted(all_taken, key=str) == sorted(job_ids, key=str)
    for owner, taken in taken_by.items():
        for job_id in taken:
            job = get_job(seeded, job_id)
            assert (job.lease_owner, job.attempts, job.status) == (owner, 1, JobStatus.RUNNING)


def test_an_expired_lease_is_taken_over_by_exactly_one_of_many_workers(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "dead-worker")

    def take_over(index: int) -> JobRecord | None:
        return claim(seeded, jobs[0], f"w{index}", EXPIRED)

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [job for job in pool.map(take_over, range(8)) if job is not None]

    assert len(winners) == 1
    stored = get_job(seeded, jobs[0])
    assert stored.lease_owner == winners[0].lease_owner != "dead-worker"
    assert stored.attempts == 2


def test_expired_running_jobs_are_offered_with_pending_ones_in_age_order(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    abandoned, alive, waiting = jobs
    claim(seeded, abandoned, "dead-worker")
    claim(seeded, alive, "w1", lease=3600)
    assert claimable(seeded, EXPIRED) == [abandoned, waiting]


def test_claimable_only_offers_jobs_of_the_requested_stage(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    with seeded.begin() as tx:
        run_id = tx.jobs.get(jobs[1]).run_id
        classification = tx.jobs.create(run_id, Stage.CLASSIFICATION, later(5))
    assert claimable(seeded, later(10), Stage.CLASSIFICATION) == [classification.id]
    assert claimable(seeded, later(10), Stage.EXTRACTION) == jobs


def test_each_takeover_counts_an_attempt_and_keeps_the_first_start_time(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    moments = [NOW, later(20), later(40), later(60)]
    for number, moment in enumerate(moments, start=1):
        job = claim(seeded, jobs[0], f"w{number}", moment)
        assert job is not None and job.attempts == number
    stored = get_job(seeded, jobs[0])
    assert (stored.attempts, stored.lease_owner, stored.started_at) == (4, "w4", NOW)
    assert stored.lease_expires_at == later(60 + LEASE)


def test_a_checkpoint_written_before_the_lease_was_lost_is_there_for_the_next_worker(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    with seeded.begin() as tx:
        tx.jobs.set_checkpoint(jobs[0], 40_000)
    resumed = claim(seeded, jobs[0], "w2", EXPIRED)
    assert resumed is not None and resumed.checkpoint == 40_000


def test_heartbeat_keeps_a_job_out_of_the_queue_past_its_original_expiry(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    with seeded.begin() as tx:
        assert tx.jobs.heartbeat(jobs[0], "w1", later(10), LEASE) is True
    assert jobs[0] not in claimable(seeded, EXPIRED)
    assert claim(seeded, jobs[0], "w2", EXPIRED) is None
    assert jobs[0] in claimable(seeded, later(10 + LEASE + 1))


def test_heartbeat_sets_the_lease_from_its_own_time_and_length(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    with seeded.begin() as tx:
        tx.jobs.heartbeat(jobs[0], "w1", later(4), 60)
    job = get_job(seeded, jobs[0])
    assert job.lease_expires_at == later(64)
    assert (job.attempts, job.started_at, job.lease_owner) == (1, NOW, "w1")


def test_a_late_heartbeat_revives_the_lease_when_nobody_took_the_job_over(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    with seeded.begin() as tx:
        assert tx.jobs.heartbeat(jobs[0], "w1", EXPIRED, LEASE) is True
        tx.jobs.assert_owned(jobs[0], "w1", later(LEASE + 2))
    assert claim(seeded, jobs[0], "w2", later(LEASE + 2)) is None


def test_a_stale_workers_heartbeat_is_refused_and_leaves_the_new_lease_alone(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    claim(seeded, jobs[0], "w2", EXPIRED)
    with seeded.begin() as tx:
        assert tx.jobs.heartbeat(jobs[0], "w1", later(LEASE + 5), 3600) is False
    job = get_job(seeded, jobs[0])
    assert (job.lease_owner, job.lease_expires_at) == ("w2", later(2 * LEASE + 1))


@pytest.mark.parametrize("state", ["never_claimed", "failed", "cancelled", "requeued"])
def test_heartbeat_is_refused_for_a_job_that_is_not_running(
    seeded: SqlUnitOfWork, jobs: list[UUID], state: str
) -> None:
    job_id = jobs[0]
    with seeded.begin() as tx:
        run_id = tx.jobs.get(job_id).run_id
        if state != "never_claimed":
            tx.jobs.claim(job_id, "w1", NOW, LEASE)
        if state in ("failed", "requeued"):
            tx.jobs.fail(job_id, later(1), "boom")
        if state == "requeued":
            assert tx.jobs.reset_failed(run_id) == 1
        if state == "cancelled":
            tx.jobs.cancel_unfinished(run_id, later(1))
    with seeded.begin() as tx:
        assert tx.jobs.heartbeat(job_id, "w1", later(2), LEASE) is False
    assert get_job(seeded, job_id).lease_expires_at != later(2 + LEASE)


def test_a_stale_worker_fails_the_ownership_check_and_its_writes_are_rolled_back(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    claim(seeded, jobs[0], "w2", EXPIRED)
    with pytest.raises(LeaseLost), seeded.begin() as tx:
        tx.jobs.set_checkpoint(jobs[0], 99)
        tx.jobs.assert_owned(jobs[0], "w1", later(LEASE + 2))
        tx.jobs.succeed(jobs[0], later(LEASE + 2))
    job = get_job(seeded, jobs[0])
    assert (job.status, job.lease_owner, job.checkpoint) == (JobStatus.RUNNING, "w2", None)
    assert job.ended_at is None


def test_the_worker_that_took_over_can_finish_the_job(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    claim(seeded, jobs[0], "w2", EXPIRED)
    with seeded.begin() as tx:
        tx.jobs.assert_owned(jobs[0], "w2", later(LEASE + 2))
        tx.jobs.succeed(jobs[0], later(LEASE + 2))
    job = get_job(seeded, jobs[0])
    assert (job.status, job.attempts, job.ended_at) == (JobStatus.SUCCEEDED, 2, later(LEASE + 2))


def test_a_job_its_owner_is_verifying_cannot_be_offered_until_that_transaction_ends(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    with seeded.begin() as owner:
        owner.jobs.assert_owned(jobs[0], "w1", later(LEASE - 1))
        assert jobs[0] not in claimable(seeded, EXPIRED), "the row is locked while w1 writes"
        owner.jobs.succeed(jobs[0], later(LEASE - 1))
    assert jobs[0] not in claimable(seeded, EXPIRED)
    assert get_job(seeded, jobs[0]).status is JobStatus.SUCCEEDED


def test_ownership_check_passes_up_to_and_including_the_expiry_instant(
    seeded: SqlUnitOfWork, jobs: list[UUID]
) -> None:
    claim(seeded, jobs[0], "w1")
    with seeded.begin() as tx:
        tx.jobs.assert_owned(jobs[0], "w1", later(LEASE))
    with seeded.begin() as tx, pytest.raises(LeaseLost, match="no longer owned by w1"):
        tx.jobs.assert_owned(jobs[0], "w1", EXPIRED)


def test_claiming_a_job_that_does_not_exist_returns_nothing(seeded: SqlUnitOfWork) -> None:
    assert claim(seeded, uuid4(), "w1") is None
