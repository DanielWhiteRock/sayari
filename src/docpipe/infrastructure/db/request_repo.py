"""Requests: the file that keeps each request's body, its source and the run it got."""

from collections.abc import Collection
from datetime import datetime
from uuid import UUID

from sqlalchemy import Connection, Row, select, update
from sqlalchemy.dialects.postgresql import insert

from docpipe.domain.enums import RunStatus
from docpipe.domain.records import NewRequest, RequestRecord
from docpipe.infrastructure.db import tables as t


def to_request(row: Row[tuple[object, ...]]) -> RequestRecord:
    return RequestRecord.model_validate(row._asdict())


class SqlRequestRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def add(self, new: NewRequest) -> bool:
        """Store the request. False when its id is already stored (a second replay)."""
        statement = (
            insert(t.requests)
            .values(**new.model_dump(mode="json") | {"id": new.id, "run_id": new.run_id})
            .on_conflict_do_nothing(index_elements=[t.requests.c.id])
            .returning(t.requests.c.id)
        )
        return self._conn.execute(statement).scalar() is not None

    def get(self, request_id: UUID) -> RequestRecord:
        query = select(t.requests).where(t.requests.c.id == request_id)
        return to_request(self._conn.execute(query).one())

    def known_ids(self, ids: Collection[UUID]) -> set[UUID]:
        if not ids:
            return set()
        query = select(t.requests.c.id).where(t.requests.c.id.in_(list(ids)))
        return set(self._conn.execute(query).scalars())

    def files_for_status(self, status: RunStatus) -> list[RequestRecord]:
        """Requests whose run has this status and whose file is still there, oldest first."""
        query = (
            select(t.requests)
            .join(t.runs, t.runs.c.id == t.requests.c.run_id)
            .where(t.runs.c.status == status.value, t.requests.c.file_deleted_at.is_(None))
            .order_by(t.requests.c.received_at, t.requests.c.id)
        )
        return [to_request(row) for row in self._conn.execute(query)]

    def mark_deleted(self, ids: Collection[UUID], now: datetime) -> None:
        if ids:
            statement = (
                update(t.requests).where(t.requests.c.id.in_(list(ids))).values(file_deleted_at=now)
            )
            self._conn.execute(statement)
