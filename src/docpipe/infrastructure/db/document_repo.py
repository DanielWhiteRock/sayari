"""Documents: the stable identity a client knows, pointing at its current run."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import Connection, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from docpipe.domain.records import DocumentRecord
from docpipe.infrastructure.db import tables as t


class SqlDocumentRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def create(self, document_id: str, now: datetime) -> None:
        statement = pg_insert(t.documents).values(id=document_id, created_at=now)
        self._conn.execute(statement.on_conflict_do_nothing(index_elements=["id"]))

    def get(self, document_id: str) -> DocumentRecord | None:
        return self._select(document_id, for_update=False)

    def lock(self, document_id: str) -> DocumentRecord | None:
        """Read the document and hold its row until the transaction ends."""
        return self._select(document_id, for_update=True)

    def set_current_run(self, document_id: str, run_id: UUID) -> None:
        self._conn.execute(
            update(t.documents).where(t.documents.c.id == document_id).values(current_run_id=run_id)
        )

    def _select(self, document_id: str, for_update: bool) -> DocumentRecord | None:
        query = select(t.documents).where(t.documents.c.id == document_id)
        row = self._conn.execute(query.with_for_update() if for_update else query).first()
        if row is None:
            return None
        return DocumentRecord(
            id=row.id, current_run_id=row.current_run_id, created_at=row.created_at
        )
