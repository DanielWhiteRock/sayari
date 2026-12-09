"""Row builders for tests: insert a valid row, overriding only what a test cares about."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Connection, insert

from docpipe.infrastructure.db import tables as t

NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)


def add_document(conn: Connection, document_id: str = "doc-1") -> str:
    conn.execute(insert(t.documents).values(id=document_id, created_at=NOW))
    return document_id


def add_run(conn: Connection, document_id: str = "doc-1", **overrides: object) -> UUID:
    values: dict[str, object] = {
        "id": uuid4(),
        "document_id": document_id,
        "run_number": 1,
        "source_text": "John Smith works at Acme Corp.",
        "text_sha256": "0" * 64,
        "size_bytes": 30,
        "status": "pending",
        "ruleset_version": 1,
        "ladder_version": 1,
        "created_at": NOW,
    }
    values.update(overrides)
    conn.execute(insert(t.runs).values(**values))
    return values["id"]  # type: ignore[return-value]


def add_job(conn: Connection, run_id: UUID, stage: str = "extraction", **overrides: object) -> UUID:
    values: dict[str, object] = {
        "id": uuid4(),
        "run_id": run_id,
        "stage": stage,
        "status": "pending",
        "created_at": NOW,
    }
    values.update(overrides)
    conn.execute(insert(t.jobs).values(**values))
    return values["id"]  # type: ignore[return-value]


def add_token(
    conn: Connection, run_id: UUID, char_start: int = 0, char_end: int = 10, **overrides: object
) -> UUID:
    values: dict[str, object] = {
        "id": uuid4(),
        "run_id": run_id,
        "text": "John Smith",
        "nlp_entity_type": "PERSON",
        "char_start": char_start,
        "char_end": char_end,
        "page_number": 1,
        "sentence_number": 1,
        "nlp_confidence": "low",
        "status": "pending",
        "tier": 1,
    }
    values.update(overrides)
    conn.execute(insert(t.tokens).values(**values))
    return values["id"]  # type: ignore[return-value]


def add_prompt(conn: Connection, name: str = "classify_v1", **overrides: object) -> UUID:
    values: dict[str, object] = {
        "id": uuid4(),
        "name": name,
        "kind": "classification",
        "version": 1,
        "template": "Classify.",
        "status": "draft",
        "created_by": "test",
        "created_at": NOW,
    }
    values.update(overrides)
    conn.execute(insert(t.prompts).values(**values))
    return values["id"]  # type: ignore[return-value]


def add_llm_call(conn: Connection, job_id: UUID, prompt_id: UUID, **overrides: object) -> UUID:
    values: dict[str, object] = {
        "id": uuid4(),
        "job_id": job_id,
        "tier": 1,
        "provider": "stub",
        "model": "stub-model",
        "prompt_id": prompt_id,
        "input_tokens": 10,
        "output_tokens": 5,
        "latency_ms": 20,
        "outcome": "ok",
        "created_at": NOW,
    }
    values.update(overrides)
    conn.execute(insert(t.llm_calls).values(**values))
    return values["id"]  # type: ignore[return-value]
