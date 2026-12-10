"""Tokens: the extracted entities and their classification."""

from collections.abc import Sequence
from datetime import datetime
from itertools import batched
from uuid import UUID

from sqlalchemy import Connection, delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from docpipe.domain.entities import ExtractedEntity, TokenClassification
from docpipe.domain.enums import Category, TokenStatus
from docpipe.domain.records import TokenFilter, TokenPage, TokenRecord
from docpipe.domain.tiers import start_tier
from docpipe.infrastructure.db import tables as t
from docpipe.infrastructure.db.token_query import query_tokens, to_token

INSERT_BATCH = 500
PENDING = TokenStatus.PENDING.value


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
        "status": PENDING,
        "tier": start_tier(entity.nlp_confidence),
    }


class SqlTokenRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def insert_extracted(self, run_id: UUID, entities: Sequence[ExtractedEntity]) -> int:
        """Insert new tokens and return how many; one already at its offsets is left alone."""
        inserted = 0
        for batch in batched(entities, INSERT_BATCH):
            rows = [new_token_row(run_id, entity) for entity in batch]
            statement = (
                pg_insert(t.tokens).values(rows).on_conflict_do_nothing().returning(t.tokens.c.id)
            )
            inserted += len(self._conn.execute(statement).all())
        return inserted

    def count(self, run_id: UUID) -> int:
        query = select(func.count()).select_from(t.tokens).where(t.tokens.c.run_id == run_id)
        return self._conn.execute(query).scalar_one()

    def reset_failed(self, run_id: UUID) -> int:
        """Failed tokens go back to pending; their tier is kept."""
        result = self._conn.execute(
            update(t.tokens)
            .where(t.tokens.c.run_id == run_id, t.tokens.c.status == TokenStatus.FAILED.value)
            .values(status=PENDING)
        )
        return result.rowcount

    def delete_for_run(self, run_id: UUID) -> None:
        """Remove a run's tokens, LLM calls and traces (traces go with their calls)."""
        run_jobs = select(t.jobs.c.id).where(t.jobs.c.run_id == run_id)
        self._conn.execute(delete(t.tokens).where(t.tokens.c.run_id == run_id))
        self._conn.execute(delete(t.llm_calls).where(t.llm_calls.c.job_id.in_(run_jobs)))

    def pending_tiers(self, run_id: UUID) -> list[int]:
        query = (
            select(t.tokens.c.tier)
            .where(t.tokens.c.run_id == run_id, t.tokens.c.status == PENDING)
            .distinct()
            .order_by(t.tokens.c.tier)
        )
        return list(self._conn.execute(query).scalars())

    def next_pending(self, run_id: UUID, tier: int, limit: int) -> list[TokenRecord]:
        query = (
            select(t.tokens)
            .where(
                t.tokens.c.run_id == run_id, t.tokens.c.tier == tier, t.tokens.c.status == PENDING
            )
            .order_by(t.tokens.c.char_start)
            .limit(limit)
        )
        return [to_token(row) for row in self._conn.execute(query)]

    def classify(
        self,
        token_id: UUID,
        result: TokenClassification,
        tier: int,
        llm_call_id: UUID | None,
        now: datetime,
    ) -> bool:
        return self._finish_pending(
            token_id,
            status=TokenStatus.CLASSIFIED.value,
            classification=result.classification.value,
            confidence=result.confidence,
            reasoning=result.reasoning,
            tier=tier,
            llm_call_id=llm_call_id,
            classified_at=now,
        )

    def escalate(self, token_id: UUID, next_tier: int) -> bool:
        return self._finish_pending(token_id, tier=next_tier)

    def needs_review(
        self,
        token_id: UUID,
        best: TokenClassification | None,
        llm_call_id: UUID | None,
        now: datetime,
    ) -> bool:
        """No tier was confident enough: flagged for a person, with the top tier's best answer.

        Without an answer (invalid output, refusal, no tier) the label is UNKNOWN.
        """
        answer = (
            {} if best is None else {"confidence": best.confidence, "reasoning": best.reasoning}
        )
        return self._finish_pending(
            token_id,
            status=TokenStatus.NEEDS_REVIEW.value,
            classification=(best.classification if best else Category.UNKNOWN).value,
            llm_call_id=llm_call_id,
            classified_at=now,
            **answer,
        )

    def fail(self, token_ids: Sequence[UUID]) -> int:
        if not token_ids:
            return 0
        result = self._conn.execute(
            update(t.tokens)
            .where(t.tokens.c.id.in_(token_ids), t.tokens.c.status == PENDING)
            .values(status=TokenStatus.FAILED.value)
        )
        return result.rowcount

    def get(self, token_id: UUID) -> TokenRecord | None:
        row = self._conn.execute(select(t.tokens).where(t.tokens.c.id == token_id)).first()
        return to_token(row) if row else None

    def query(self, flt: TokenFilter) -> TokenPage:
        return query_tokens(self._conn, flt)

    def _finish_pending(self, token_id: UUID, **values: object) -> bool:
        """Change a token only while it is pending, so a repeated write is a no-op."""
        result = self._conn.execute(
            update(t.tokens)
            .where(t.tokens.c.id == token_id, t.tokens.c.status == PENDING)
            .values(**values)
        )
        return result.rowcount == 1
