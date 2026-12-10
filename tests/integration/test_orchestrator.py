"""The orchestrator: spawn one worker per claimable job, within per-stage limits."""

from uuid import UUID

import pytest

from docpipe.application.submission import SubmitDocument
from docpipe.domain.enums import Stage
from docpipe.entrypoints.orchestrator import Orchestrator
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.classification import LEASE, numbered_text, prepare
from tests.support.fakes import FakeClock


class FakeChild:
    """A worker process that runs until the test says it has exited."""

    def __init__(self) -> None:
        self.exit_code: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        self.exit_code = -15

    def wait(self, timeout: float | None = None) -> int:
        return self.exit_code or 0


class Spawner:
    def __init__(self) -> None:
        self.spawned: list[tuple[Stage, UUID]] = []
        self.children: dict[UUID, FakeChild] = {}

    def __call__(self, stage: Stage, job_id: UUID) -> FakeChild:
        self.spawned.append((stage, job_id))
        self.children[job_id] = FakeChild()
        return self.children[job_id]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def spawner() -> Spawner:
    return Spawner()


def orchestrator(
    uow: SqlUnitOfWork,
    spawner: Spawner,
    clock: FakeClock,
    extraction: int = 2,
    classification: int = 3,
) -> Orchestrator:
    limits = {Stage.EXTRACTION: extraction, Stage.CLASSIFICATION: classification}
    return Orchestrator(uow, spawner, clock, limits)


def submit_many(uow: SqlUnitOfWork, clock: FakeClock, count: int) -> list[UUID]:
    job_ids = []
    for index in range(count):
        run = SubmitDocument(uow, clock).execute(f"doc-{index}", "Some text.").run
        with uow.begin() as tx:
            job_ids.append(tx.jobs.for_run(run.id)[0].id)
        clock.advance(1)
    return job_ids


def classification_jobs(uow: SqlUnitOfWork, clock: FakeClock, count: int) -> list[UUID]:
    """Jobs created a second apart, so the oldest-first order the orchestrator uses is defined."""
    job_ids = []
    for index in range(count):
        job_ids.append(prepare(uow, clock, numbered_text(2), document_id=f"doc-{index}")[1].id)
        clock.advance(1)
    return job_ids


def test_tick_with_nothing_to_do_spawns_nothing(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    assert orchestrator(seeded, spawner, clock).tick() == []


def test_tick_spawns_up_to_the_stage_limit(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    jobs = classification_jobs(seeded, clock, 5)
    spawned = orchestrator(seeded, spawner, clock, classification=3).tick()
    assert spawned == jobs[:3]
    assert spawner.spawned == [(Stage.CLASSIFICATION, job_id) for job_id in jobs[:3]]


def test_tick_does_not_respawn_a_job_with_a_live_child(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    jobs = submit_many(seeded, clock, 1)
    conductor = orchestrator(seeded, spawner, clock)
    assert conductor.tick() == jobs
    assert conductor.tick() == [] and conductor.tick() == []
    assert len(spawner.spawned) == 1


def test_a_finished_child_frees_its_slot_for_the_next_job(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    jobs = submit_many(seeded, clock, 3)
    conductor = orchestrator(seeded, spawner, clock, extraction=2)
    assert conductor.tick() == jobs[:2]
    with seeded.begin() as tx:
        tx.jobs.claim(jobs[0], "w", clock.now(), LEASE)
        tx.jobs.succeed(jobs[0], clock.now())
    spawner.children[jobs[0]].exit_code = 0
    assert conductor.tick() == [jobs[2]]


def test_tick_respawns_after_child_exit_and_lease_expiry(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    jobs = submit_many(seeded, clock, 1)
    conductor = orchestrator(seeded, spawner, clock)
    conductor.tick()
    with seeded.begin() as tx:
        tx.jobs.claim(jobs[0], "w1", clock.now(), LEASE)
    spawner.children[jobs[0]].exit_code = -9
    assert conductor.tick() == []
    clock.advance(LEASE + 1)
    assert conductor.tick() == jobs
    assert len(spawner.spawned) == 2


def test_a_child_that_died_before_claiming_is_respawned_at_once(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    jobs = submit_many(seeded, clock, 1)
    conductor = orchestrator(seeded, spawner, clock)
    conductor.tick()
    spawner.children[jobs[0]].exit_code = 1
    assert conductor.tick() == jobs


def test_extraction_and_classification_limits_are_independent(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    classify = classification_jobs(seeded, clock, 4)
    with seeded.begin() as tx:
        extract = [
            tx.jobs.for_run(SubmitDocument(seeded, clock).execute(f"new-{index}", "Text.").run.id)[
                0
            ].id
            for index in range(3)
        ]
    spawned = orchestrator(seeded, spawner, clock, extraction=1, classification=2).tick()
    assert spawned == [extract[0], *classify[:2]]


def test_cancelled_and_finished_jobs_are_never_spawned(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    submit_many(seeded, clock, 2)
    with seeded.begin() as tx:
        tx.connection.exec_driver_sql("update jobs set status = 'cancelled'")
    assert orchestrator(seeded, spawner, clock).tick() == []


def test_shutdown_terminates_live_children(
    seeded: SqlUnitOfWork, spawner: Spawner, clock: FakeClock
) -> None:
    jobs = submit_many(seeded, clock, 2)
    conductor = orchestrator(seeded, spawner, clock)
    conductor.tick()
    spawner.children[jobs[0]].exit_code = 0
    conductor.shutdown()
    assert spawner.children[jobs[1]].terminated and not spawner.children[jobs[0]].terminated
