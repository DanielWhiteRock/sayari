"""Runs: one processing attempt of a document, and its progress counters."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import Connection, Row, func, insert, select, update

from docpipe.domain.enums import RunStatus
from docpipe.domain.records import NewRun, RunRecord
from docpipe.infrastructure.db import tables as t

RECORD_COLUMNS = [column for column in t.runs.c if column.name != "source_text"]
IN_PROGRESS = {RunStatus.PENDING, RunStatus.EXTRACTING, RunStatus.CLASSIFYING}
FINISHED = {RunStatus.COMPLETED, RunStatus.FAILED}


def to_run(row: Row[tuple[object, ...]]) -> RunRecord:
    return RunRecord.model_validate(row._asdict())


class SqlRunRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def create(self, new: NewRun) -> RunRecord:
        statement = (
            insert(t.runs)
            .values(status=RunStatus.PENDING.value, **new.model_dump())
            .returning(*RECORD_COLUMNS)
        )
        return to_run(self._conn.execute(statement).one())

    def get(self, run_id: UUID) -> RunRecord:
        query = select(*RECORD_COLUMNS).where(t.runs.c.id == run_id)
        return to_run(self._conn.execute(query).one())

    def source_text(self, run_id: UUID) -> str:
        query = select(t.runs.c.source_text).where(t.runs.c.id == run_id)
        text: str = self._conn.execute(query).scalar_one()
        return text

    def current(self, limit: int, offset: int) -> tuple[list[RunRecord], int]:
        """The current run of every document, newest first, and how many there are."""
        current = t.runs.join(t.documents, t.documents.c.current_run_id == t.runs.c.id)
        total: int = self._conn.execute(select(func.count()).select_from(current)).scalar_one()
        query = (
            select(*RECORD_COLUMNS)
            .select_from(current)
            .order_by(t.runs.c.created_at.desc(), t.runs.c.document_id)
            .limit(limit)
            .offset(offset)
        )
        return [to_run(row) for row in self._conn.execute(query)], total

    def set_status(self, run_id: UUID, status: RunStatus, now: datetime) -> None:
        """Set the status; completed_at follows it (set when finished, cleared when reopened)."""
        values: dict[str, object] = {"status": status.value}
        if status in FINISHED:
            values["completed_at"] = now
        elif status in IN_PROGRESS:
            values["completed_at"] = None
        self._conn.execute(update(t.runs).where(t.runs.c.id == run_id).values(**values))

    def set_total_tokens(self, run_id: UUID, total: int) -> None:
        self._conn.execute(update(t.runs).where(t.runs.c.id == run_id).values(total_tokens=total))

    def add_progress(self, run_id: UUID, processed: int, failed: int) -> None:
        self._conn.execute(
            update(t.runs)
            .where(t.runs.c.id == run_id)
            .values(
                processed_count=t.runs.c.processed_count + processed,
                failed_count=t.runs.c.failed_count + failed,
            )
        )

    def subtract_failed(self, run_id: UUID, count: int) -> None:
        """Failed tokens going back to pending are no longer processed or failed."""
        self.add_progress(run_id, -count, -count)
