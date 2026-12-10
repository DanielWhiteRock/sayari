"""The heartbeat loop: it keeps a lease alive and reports, once, when the lease is taken away."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import cast
from uuid import UUID, uuid4

from docpipe.domain.repositories import UnitOfWork
from docpipe.entrypoints.heartbeat import Heartbeat
from tests.support.fakes import FakeClock

WAIT = 5.0
INTERVAL = 0.005


class ScriptedLease:
    """Stands in for the job table: answers each heartbeat from a script, then repeats the last."""

    def __init__(self, *answers: bool | Exception) -> None:
        self._answers = list(answers)
        self.beats = 0
        self.script_done = threading.Event()

    def heartbeat(self, job_id: UUID, owner: str, now: datetime, lease_seconds: int) -> bool:
        answer = self._answers[min(self.beats, len(self._answers) - 1)]
        self.beats += 1
        if self.beats >= len(self._answers):
            self.script_done.set()
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeTransaction:
    def __init__(self, jobs: ScriptedLease) -> None:
        self.jobs = jobs


class FakeUow:
    def __init__(self, jobs: ScriptedLease) -> None:
        self._jobs = jobs

    @contextmanager
    def begin(self) -> Iterator[FakeTransaction]:
        yield FakeTransaction(self._jobs)


def heartbeat(lease: ScriptedLease) -> Heartbeat:
    uow = cast(UnitOfWork, FakeUow(lease))
    return Heartbeat(uow, uuid4(), "me", FakeClock(), lease_seconds=15, interval=INTERVAL)


def test_the_loop_keeps_beating_while_the_lease_is_held_and_stops_when_the_job_is_done() -> None:
    lease = ScriptedLease(True, True, True, True)
    done, lost = threading.Event(), threading.Event()
    thread = heartbeat(lease).start(done, lost.set)
    assert lease.script_done.wait(WAIT), "the loop stopped beating early"
    done.set()
    thread.join(WAIT)
    assert not thread.is_alive() and not lost.is_set()
    assert lease.beats >= 4


def test_a_lease_that_was_held_and_is_then_refused_is_reported_once_and_ends_the_loop() -> None:
    lease = ScriptedLease(True, True, False)
    done = threading.Event()
    reports: list[int] = []
    reported = threading.Event()

    def on_lost() -> None:
        reports.append(lease.beats)
        reported.set()

    thread = heartbeat(lease).start(done, on_lost)
    assert reported.wait(WAIT), "the lost lease was never reported"
    thread.join(WAIT)
    assert not thread.is_alive(), "the loop must end once the lease is lost"
    assert reports == [3], "reported exactly once, on the first refused beat"
    assert lease.beats == 3


def test_a_lease_that_was_never_held_is_not_reported_as_lost() -> None:
    lease = ScriptedLease(False, False, False, False, False)
    done, lost = threading.Event(), threading.Event()
    thread = heartbeat(lease).start(done, lost.set)
    assert lease.script_done.wait(WAIT)
    done.set()
    thread.join(WAIT)
    assert not lost.is_set(), "a worker that has not claimed its job yet must not be stopped"


def test_a_database_error_during_a_beat_is_not_a_lost_lease() -> None:
    lease = ScriptedLease(True, ConnectionError("blip"), ConnectionError("blip"), True, True)
    done, lost = threading.Event(), threading.Event()
    thread = heartbeat(lease).start(done, lost.set)
    assert lease.script_done.wait(WAIT), "the loop died on a database error"
    done.set()
    thread.join(WAIT)
    assert not lost.is_set() and lease.beats >= 5


def test_a_refusal_after_a_database_blip_is_still_reported() -> None:
    lease = ScriptedLease(True, ConnectionError("blip"), False)
    done, lost = threading.Event(), threading.Event()
    thread = heartbeat(lease).start(done, lost.set)
    assert lost.wait(WAIT)
    thread.join(WAIT)
    assert not thread.is_alive()


def test_a_job_that_finishes_before_the_first_interval_never_beats() -> None:
    lease = ScriptedLease(True)
    done, lost = threading.Event(), threading.Event()
    done.set()
    uow = cast(UnitOfWork, FakeUow(lease))
    slow = Heartbeat(uow, uuid4(), "me", FakeClock(), lease_seconds=15, interval=60)
    thread = slow.start(done, lost.set)
    thread.join(WAIT)
    assert not thread.is_alive() and lease.beats == 0 and not lost.is_set()


def test_the_loop_runs_on_a_daemon_thread_so_it_cannot_keep_a_worker_alive() -> None:
    done = threading.Event()
    thread = heartbeat(ScriptedLease(True)).start(done, lambda: None)
    try:
        assert thread.daemon
    finally:
        done.set()
        thread.join(WAIT)
