"""Fail a job that cannot even start, so the client sees why instead of waiting forever."""

from uuid import UUID

from docpipe.domain.enums import RunStatus
from docpipe.domain.ports import Clock
from docpipe.domain.repositories import UnitOfWork


class FailJob:
    def __init__(self, uow: UnitOfWork, clock: Clock, lease_seconds: int) -> None:
        self._uow = uow
        self._clock = clock
        self._lease_seconds = lease_seconds

    def execute(self, job_id: UUID, owner: str, reason: str) -> bool:
        """Claim the job and mark it and its run failed. False if it was not claimable."""
        with self._uow.begin() as tx:
            now = self._clock.now()
            job = tx.jobs.claim(job_id, owner, now, self._lease_seconds)
            if job is None:
                return False
            tx.jobs.fail(job.id, now, reason)
            tx.runs.set_status(job.run_id, RunStatus.FAILED, now)
            return True
