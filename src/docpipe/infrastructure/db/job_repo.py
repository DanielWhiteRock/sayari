"""Jobs: one stage of one run. The queue, the lease and the stage timestamps."""

from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import ColumnElement, Connection, Row, func, insert, or_, select, update

from docpipe.domain.enums import JobStatus, Stage
from docpipe.domain.errors import LeaseLost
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


def is_claimable(now: datetime) -> ColumnElement[bool]:
    """Pending, or running with a lease that has run out."""
    expired = (t.jobs.c.status == JobStatus.RUNNING.value) & (t.jobs.c.lease_expires_at < now)
    return or_(t.jobs.c.status == JobStatus.PENDING.value, expired)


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

    def lock_for_run(self, run_id: UUID) -> list[JobRecord]:
        """The run's jobs, locked until the transaction ends: no worker can commit meanwhile."""
        query = select(t.jobs).where(t.jobs.c.run_id == run_id).order_by(t.jobs.c.created_at)
        return [to_job(row) for row in self._conn.execute(query.with_for_update())]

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

    def claimable(self, stage: Stage, now: datetime, limit: int) -> list[JobRecord]:
        """Oldest claimable jobs of a stage, skipping rows another transaction holds."""
        query = (
            select(t.jobs)
            .where(t.jobs.c.stage == stage.value, is_claimable(now))
            .order_by(t.jobs.c.created_at)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        return [to_job(row) for row in self._conn.execute(query)]

    def claim(
        self, job_id: UUID, owner: str, now: datetime, lease_seconds: int
    ) -> JobRecord | None:
        """Take the job if it is claimable. One atomic update, so one claimer wins."""
        statement = (
            update(t.jobs)
            .where(t.jobs.c.id == job_id, is_claimable(now))
            .values(
                status=JobStatus.RUNNING.value,
                lease_owner=owner,
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                attempts=t.jobs.c.attempts + 1,
                started_at=func.coalesce(t.jobs.c.started_at, now),
            )
            .returning(t.jobs)
        )
        row = self._conn.execute(statement).first()
        return to_job(row) if row else None

    def heartbeat(self, job_id: UUID, owner: str, now: datetime, lease_seconds: int) -> bool:
        result = self._conn.execute(
            update(t.jobs)
            .where(
                t.jobs.c.id == job_id,
                t.jobs.c.lease_owner == owner,
                t.jobs.c.status == JobStatus.RUNNING.value,
            )
            .values(lease_expires_at=now + timedelta(seconds=lease_seconds))
        )
        return result.rowcount == 1

    def assert_owned(self, job_id: UUID, owner: str, now: datetime) -> None:
        """Lock the job row and fail unless this owner still holds a live lease."""
        query = select(t.jobs).where(t.jobs.c.id == job_id).with_for_update()
        job = to_job(self._conn.execute(query).one())
        expired = job.lease_expires_at is None or job.lease_expires_at < now
        if job.status is not JobStatus.RUNNING or job.lease_owner != owner or expired:
            raise LeaseLost(f"job {job_id} is no longer owned by {owner}")

    def set_checkpoint(self, job_id: UUID, offset: int) -> None:
        self._conn.execute(update(t.jobs).where(t.jobs.c.id == job_id).values(checkpoint=offset))

    def succeed(self, job_id: UUID, now: datetime) -> None:
        self._finish(job_id, JobStatus.SUCCEEDED, now, error=None)

    def fail(self, job_id: UUID, now: datetime, error: str) -> None:
        self._finish(job_id, JobStatus.FAILED, now, error)

    def _finish(self, job_id: UUID, status: JobStatus, now: datetime, error: str | None) -> None:
        self._conn.execute(
            update(t.jobs)
            .where(t.jobs.c.id == job_id)
            .values(
                status=status.value,
                ended_at=now,
                last_error=error,
                lease_owner=None,
                lease_expires_at=None,
            )
        )
