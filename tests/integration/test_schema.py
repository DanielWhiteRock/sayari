"""The schema itself rejects invalid state, whatever the application does."""

from uuid import uuid4

import pytest
from sqlalchemy import Connection, insert, text
from sqlalchemy.exc import IntegrityError

from docpipe.infrastructure.db import tables as t
from tests.support.db import (
    NOW,
    add_document,
    add_job,
    add_llm_call,
    add_prompt,
    add_run,
    add_token,
)

EXPECTED_TABLES = {
    "documents", "runs", "jobs", "tokens", "llm_calls", "llm_traces",
    "prompts", "entity_ruler_patterns", "escalation_tiers", "golden_set",
}  # fmt: skip

EXPECTED_INDEXES = {
    "ix_jobs_claimable", "ix_runs_document", "ix_tokens_run_classification",
    "ix_tokens_run_page", "ix_tokens_pending", "ix_tokens_classification",
    "ix_tokens_llm_call", "ix_llm_calls_job_created", "ix_llm_calls_prompt",
    "ix_entity_ruler_patterns_version", "ix_golden_set_dataset_stage",
    "uq_prompts_one_active",
}  # fmt: skip


@pytest.fixture
def run_id(conn: Connection) -> object:
    add_document(conn)
    return add_run(conn)


def test_all_ten_tables_exist(conn: Connection) -> None:
    rows = conn.execute(text("select tablename from pg_tables where schemaname = 'public'"))
    assert {row.tablename for row in rows} >= EXPECTED_TABLES


def test_all_expected_indexes_exist(conn: Connection) -> None:
    rows = conn.execute(text("select indexname from pg_indexes where schemaname = 'public'"))
    assert {row.indexname for row in rows} >= EXPECTED_INDEXES


def test_run_numbers_are_unique_per_document(conn: Connection, run_id: object) -> None:
    with pytest.raises(IntegrityError):
        add_run(conn, run_number=1)


def test_same_run_number_is_fine_for_another_document(conn: Connection, run_id: object) -> None:
    add_document(conn, "doc-2")
    add_run(conn, "doc-2", run_number=1)


def test_one_job_per_run_and_stage(conn: Connection, run_id: object) -> None:
    add_job(conn, run_id, "extraction")  # type: ignore[arg-type]
    add_job(conn, run_id, "classification")  # type: ignore[arg-type]
    with pytest.raises(IntegrityError):
        add_job(conn, run_id, "extraction")  # type: ignore[arg-type]


def test_token_offsets_unique_per_run(conn: Connection, run_id: object) -> None:
    add_token(conn, run_id, 0, 10)  # type: ignore[arg-type]
    with pytest.raises(IntegrityError):
        add_token(conn, run_id, 0, 10)  # type: ignore[arg-type]


def test_same_offsets_allowed_in_another_run(conn: Connection, run_id: object) -> None:
    add_token(conn, run_id, 0, 10)  # type: ignore[arg-type]
    other = add_run(conn, run_number=2)
    add_token(conn, other, 0, 10)


def test_char_end_must_exceed_char_start(conn: Connection, run_id: object) -> None:
    with pytest.raises(IntegrityError):
        add_token(conn, run_id, 5, 5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "column,value",
    [("status", "done"), ("nlp_confidence", "medium"), ("classification", "ORG")],
)
def test_token_enum_columns_reject_unknown_values(
    conn: Connection, run_id: object, column: str, value: str
) -> None:
    with pytest.raises(IntegrityError):
        add_token(conn, run_id, **{column: value})  # type: ignore[arg-type]


def test_unknown_run_status_is_rejected(conn: Connection) -> None:
    add_document(conn)
    with pytest.raises(IntegrityError):
        add_run(conn, status="paused")


@pytest.mark.parametrize("column,value", [("status", "queued"), ("stage", "ocr")])
def test_job_enum_columns_reject_unknown_values(
    conn: Connection, run_id: object, column: str, value: str
) -> None:
    with pytest.raises(IntegrityError):
        add_job(conn, run_id, **{column: value})  # type: ignore[arg-type]


def test_prompt_versions_are_unique_per_name(conn: Connection) -> None:
    add_prompt(conn, version=1)
    with pytest.raises(IntegrityError):
        add_prompt(conn, version=1)


def test_only_one_active_prompt_per_name(conn: Connection) -> None:
    add_prompt(conn, version=1, status="active")
    with pytest.raises(IntegrityError):
        add_prompt(conn, version=2, status="active")


def test_two_names_can_each_have_an_active_prompt(conn: Connection) -> None:
    add_prompt(conn, "classify_v1", status="active")
    add_prompt(conn, "judge_v1", kind="judge", status="active")


def test_one_tier_per_ladder_level(conn: Connection) -> None:
    row = {
        "id": uuid4(), "ladder_version": 1, "level": 0, "context_scope": "none",
        "accept_threshold": 1.0, "batch_size": 50, "status": "active",
    }  # fmt: skip
    conn.execute(insert(t.escalation_tiers).values(**row))
    with pytest.raises(IntegrityError):
        conn.execute(insert(t.escalation_tiers).values(**(row | {"id": uuid4()})))


def test_run_requires_an_existing_document(conn: Connection) -> None:
    with pytest.raises(IntegrityError):
        add_run(conn, "missing-doc")


def test_document_and_first_run_can_be_created_in_one_transaction(conn: Connection) -> None:
    run_id = uuid4()
    conn.execute(insert(t.documents).values(id="doc-9", current_run_id=run_id, created_at=NOW))
    add_run(conn, "doc-9", id=run_id)
    conn.commit()
    assert conn.execute(text("select current_run_id from documents")).scalar_one() == run_id


def test_trace_is_deleted_with_its_call(conn: Connection, run_id: object) -> None:
    job_id = add_job(conn, run_id)  # type: ignore[arg-type]
    call_id = add_llm_call(conn, job_id, add_prompt(conn))
    conn.execute(insert(t.llm_traces).values(llm_call_id=call_id, request={"a": 1}, response={}))
    conn.execute(text("delete from llm_calls"))
    assert conn.execute(text("select count(*) from llm_traces")).scalar_one() == 0


def test_deleting_a_call_keeps_the_token_but_clears_its_link(
    conn: Connection, run_id: object
) -> None:
    job_id = add_job(conn, run_id)  # type: ignore[arg-type]
    call_id = add_llm_call(conn, job_id, add_prompt(conn))
    token_id = add_token(conn, run_id, llm_call_id=call_id)  # type: ignore[arg-type]
    conn.execute(text("delete from llm_calls"))
    row = conn.execute(text("select llm_call_id from tokens where id = :id"), {"id": token_id})
    assert row.scalar_one() is None


def test_counters_default_to_zero(conn: Connection, run_id: object) -> None:
    row = conn.execute(text("select processed_count, failed_count, total_tokens from runs")).one()
    assert (row.processed_count, row.failed_count, row.total_tokens) == (0, 0, None)
