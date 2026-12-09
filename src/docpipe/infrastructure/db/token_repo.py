"""Tokens: the extracted entities and their classification."""

from collections.abc import Sequence
from itertools import batched
from uuid import UUID

from sqlalchemy import Connection, delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.enums import TokenStatus
from docpipe.domain.tiers import start_tier
from docpipe.infrastructure.db import tables as t

INSERT_BATCH = 500


def new_token_row(run_id: UUID, entity: ExtractedEntity) -> dict[str, object]:
    """A freshly extracted token: pending, on the tier its band starts at."""
    return {
        "run_id": run_id,
        "text": entity.text,
        "nlp_entity_type": entity.nlp_entity_type,
        "char_start": entity.char_start,
        "char_end": entity.char_end,
        "page_number": entity.page_number,
        "sentence_number": entity.sentence_number,
        "nlp_confidence": entity.nlp_confidence.value,
        "status": TokenStatus.PENDING.value,
        "tier": start_tier(entity.nlp_confidence),
    }


class SqlTokenRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def insert_extracted(self, run_id: UUID, entities: Sequence[ExtractedEntity]) -> int:
        """Insert new tokens; one already stored at the same offsets is left alone."""
        inserted = 0
        for batch in batched(entities, INSERT_BATCH):
            rows = [new_token_row(run_id, entity) for entity in batch]
            statement = pg_insert(t.tokens).values(rows).on_conflict_do_nothing()
            inserted += self._conn.execute(statement).rowcount
        return inserted

    def count(self, run_id: UUID) -> int:
        query = select(func.count()).select_from(t.tokens).where(t.tokens.c.run_id == run_id)
        return self._conn.execute(query).scalar_one()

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
