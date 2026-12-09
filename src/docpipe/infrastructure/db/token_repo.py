"""Tokens: the extracted entities and their classification."""

from uuid import UUID

from sqlalchemy import Connection, delete, select, update

from docpipe.domain.enums import TokenStatus
from docpipe.infrastructure.db import tables as t


class SqlTokenRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def reset_failed(self, run_id: UUID) -> int:
        """Failed tokens go back to pending; their tier is kept."""
        result = self._conn.execute(
            update(t.tokens)
            .where(t.tokens.c.run_id == run_id, t.tokens.c.status == TokenStatus.FAILED.value)
            .values(status=TokenStatus.PENDING.value)
        )
        return result.rowcount

    def delete_for_run(self, run_id: UUID) -> None:
        """Remove a run's tokens, LLM calls and traces (traces go with their calls)."""
        run_jobs = select(t.jobs.c.id).where(t.jobs.c.run_id == run_id)
        self._conn.execute(delete(t.tokens).where(t.tokens.c.run_id == run_id))
        self._conn.execute(delete(t.llm_calls).where(t.llm_calls.c.job_id.in_(run_jobs)))
