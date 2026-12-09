"""Jobs: one stage of one run. The queue, the lease and the stage timestamps."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import Connection, Row, insert, select, update

from docpipe.domain.enums import JobStatus, Stage
from docpipe.domain.records import JobRecord
from docpipe.infrastructure.db import tables as t

UNFINISHED = [JobStatus.PENDING.value, JobStatus.RUNNING.value]
REQUEUED: dict[str, object] = {
    "status": JobStatus.PENDING.value,
    "attempts": 0,
    "lease_owner": None,
    "lease_expires_at": None,
    "ended_at": None,
    "last_error": None,
}


def to_job(row: Row[tuple[object, ...]]) -> JobRecord:
    return JobRecord.model_validate(row._asdict())


class SqlJobRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def create(self, run_id: UUID, stage: Stage, now: datetime) -> JobRecord:
        statement = (
            insert(t.jobs)
            .values(
                run_id=run_id, stage=stage.value, status=JobStatus.PENDING.value, created_at=now
            )
            .returning(t.jobs)
        )
        return to_job(self._conn.execute(statement).one())

    def get(self, job_id: UUID) -> JobRecord:
        return to_job(self._conn.execute(select(t.jobs).where(t.jobs.c.id == job_id)).one())

    def for_run(self, run_id: UUID) -> list[JobRecord]:
        query = select(t.jobs).where(t.jobs.c.run_id == run_id).order_by(t.jobs.c.created_at)
        return [to_job(row) for row in self._conn.execute(query)]

    def cancel_unfinished(self, run_id: UUID, now: datetime) -> None:
        self._conn.execute(
            update(t.jobs)
            .where(t.jobs.c.run_id == run_id, t.jobs.c.status.in_(UNFINISHED))
            .values(status=JobStatus.CANCELLED.value, ended_at=now, lease_owner=None)
        )

    def reset_failed(self, run_id: UUID) -> int:
        """Put the run's failed jobs back in the queue with a fresh attempt count."""
        result = self._conn.execute(
            update(t.jobs)
            .where(t.jobs.c.run_id == run_id, t.jobs.c.status == JobStatus.FAILED.value)
            .values(**REQUEUED)
        )
        return result.rowcount

    def reopen(self, run_id: UUID, stage: Stage) -> bool:
        """Put a succeeded job back in the queue because it has new work."""
        result = self._conn.execute(
            update(t.jobs)
            .where(
                t.jobs.c.run_id == run_id,
                t.jobs.c.stage == stage.value,
                t.jobs.c.status == JobStatus.SUCCEEDED.value,
            )
            .values(**REQUEUED)
        )
        return result.rowcount == 1
