"""Command: watch the job queue and run one worker process per job, within stage limits.

    python -m docpipe.entrypoints.orchestrator

Locally a worker is a subprocess; in production the same command runs as a Kubernetes Job.
"""

import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from typing import Protocol
from uuid import UUID

from sqlalchemy.exc import InterfaceError, OperationalError

from docpipe.domain.enums import Stage
from docpipe.domain.ports import Clock
from docpipe.domain.repositories import UnitOfWork
from docpipe.infrastructure.db.engine import create_engine_from
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.logging import configure_logging, error_fields, get_logger
from docpipe.infrastructure.settings import Settings
from docpipe.infrastructure.system import SystemClock

COMMANDS = {Stage.EXTRACTION: "extract", Stage.CLASSIFICATION: "classify"}
STOP_WAIT_SECONDS = 5.0


class Child(Protocol):
    """The part of a process handle the orchestrator uses."""

    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


Spawn = Callable[[Stage, UUID], Child]


def spawn_worker(stage: Stage, job_id: UUID) -> Child:
    command = [sys.executable, "-m", "docpipe.entrypoints.worker", COMMANDS[stage]]
    return subprocess.Popen([*command, "--job-id", str(job_id)])


class Orchestrator:
    def __init__(
        self, uow: UnitOfWork, spawn: Spawn, clock: Clock, limits: Mapping[Stage, int]
    ) -> None:
        self._uow = uow
        self._spawn = spawn
        self._clock = clock
        self._limits = limits
        self._children: dict[UUID, tuple[Stage, Child]] = {}

    def tick(self) -> list[UUID]:
        """Forget exited workers, then start workers for claimable jobs in free slots."""
        self._reap()
        spawned: list[UUID] = []
        for stage, limit in self._limits.items():
            for job_id in self._startable(stage, limit):
                self._children[job_id] = (stage, self._spawn(stage, job_id))
                spawned.append(job_id)
        return spawned

    def shutdown(self) -> None:
        """Stop the workers still running. Their jobs are resumed after the lease runs out."""
        self._reap()
        for _, child in self._children.values():
            child.terminate()
        for _, child in self._children.values():
            child.wait(STOP_WAIT_SECONDS)

    def _reap(self) -> None:
        exited = [
            job_id for job_id, (_, child) in self._children.items() if child.poll() is not None
        ]
        for job_id in exited:
            del self._children[job_id]

    def _startable(self, stage: Stage, limit: int) -> list[UUID]:
        """Claimable jobs of a stage that have no live worker, as many as there are free slots."""
        running = sum(1 for kind, _ in self._children.values() if kind is stage)
        free = limit - running
        if free <= 0:
            return []
        with self._uow.begin() as tx:
            jobs = tx.jobs.claimable(stage, self._clock.now(), free + running)
        return [job.id for job in jobs if job.id not in self._children][:free]


def main() -> int:
    settings = Settings()
    configure_logging("orchestrator", settings.log_dir)
    log = get_logger()
    limits = {
        Stage.EXTRACTION: settings.extraction_concurrency,
        Stage.CLASSIFICATION: settings.classification_concurrency,
    }
    uow = SqlUnitOfWork(create_engine_from(settings))
    orchestrator = Orchestrator(uow, spawn_worker, SystemClock(), limits)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    log.info("orchestrator started", limits={stage.value: n for stage, n in limits.items()})
    while not stop.is_set():
        try:
            for job_id in orchestrator.tick():
                log.info("worker spawned", job_id=str(job_id))
        except (OperationalError, InterfaceError) as error:
            log.critical("database unavailable", **error_fields(error))
        except Exception as error:
            log.error("tick failed", **error_fields(error))
        stop.wait(settings.poll_seconds)
    orchestrator.shutdown()
    log.info("orchestrator stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
