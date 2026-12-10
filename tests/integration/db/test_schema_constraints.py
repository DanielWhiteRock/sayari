"""Bad rows are refused by the schema itself, for every table, whatever the code above does."""

import re
from datetime import UTC, datetime, timedelta, timezone
from enum import StrEnum
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Connection, insert, null, select, text
from sqlalchemy.exc import IntegrityError

from docpipe.domain import enums
from docpipe.infrastructure.db import tables as t
from tests.support.db import NOW, add_document, add_job, add_llm_call, add_prompt, add_run

TABLES = sorted(t.metadata.tables)


class Rows:
    """A valid row for every table, on top of one document, run, job, prompt and LLM call."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        add_document(conn)
        self.run = add_run(conn)
        self.job = add_job(conn, self.run)
        self.prompt = add_prompt(conn)
        self.call = add_llm_call(conn, self.job, self.prompt)

    def values(self, table: str) -> dict[str, object]:
        rows: dict[str, dict[str, object]] = {
            "documents": {"id": "doc-2", "created_at": NOW},
            "runs": {
                "document_id": "doc-1", "run_number": 2, "source_text": "Text.",
                "text_sha256": "0" * 64, "size_bytes": 5, "status": "pending",
                "ruleset_version": 1, "ladder_version": 1, "created_at": NOW,
            },
            "jobs": {
                "run_id": self.run, "stage": "classification", "status": "pending",
                "created_at": NOW,
            },
            "tokens": {
                "run_id": self.run, "text": "Acme", "nlp_entity_type": "ORG", "char_start": 0,
                "char_end": 4, "page_number": 1, "sentence_number": 1, "nlp_confidence": "low",
                "status": "pending", "tier": 1,
            },
            "llm_calls": {
                "job_id": self.job, "tier": 1, "provider": "stub", "model": "m",
                "prompt_id": self.prompt, "input_tokens": 1, "output_tokens": 1, "latency_ms": 1,
                "outcome": "ok", "created_at": NOW,
            },
            "llm_traces": {"llm_call_id": self.call, "request": {"a": 1}, "response": {}},
            "prompts": {
                "name": "judge_v1", "kind": "judge", "version": 1, "template": "Judge.",
                "status": "draft", "created_by": "test",
            },
            "entity_ruler_patterns": {
                "ruleset_version": 1, "label": "PRODUCT", "pattern": "Widget",
                "confidence": "high", "status": "draft", "created_by": "test",
            },
            "escalation_tiers": {
                "ladder_version": 1, "level": 1, "model": "m", "prompt_id": self.prompt,
                "context_scope": "sentence", "accept_threshold": 0.8, "batch_size": 10,
                "status": "draft",
            },
            "requests": {
                "id": uuid4(), "document_id": "doc-1", "run_id": self.run,
                "file_name": "x.json", "source": "api", "received_at": NOW,
            },
            "golden_set": {
                "dataset": "default", "target_stage": "extraction", "text": "Acme.",
                "expected": {"entities": []}, "created_by": "test",
            },
        }  # fmt: skip
        return rows[table]

    def insert(self, table: str, **overrides: object) -> None:
        values = self.values(table) | overrides
        self.conn.execute(insert(t.metadata.tables[table]).values(**values))


@pytest.fixture
def rows(conn: Connection) -> Rows:
    return Rows(conn)


ENUM_COLUMNS: list[tuple[str, str, type[StrEnum]]] = [
    ("runs", "status", enums.RunStatus),
    ("jobs", "stage", enums.Stage),
    ("jobs", "status", enums.JobStatus),
    ("tokens", "status", enums.TokenStatus),
    ("tokens", "nlp_confidence", enums.NlpConfidence),
    ("tokens", "classification", enums.Category),
    ("llm_calls", "outcome", enums.LlmOutcome),
    ("prompts", "kind", enums.PromptKind),
    ("prompts", "status", enums.ConfigStatus),
    ("entity_ruler_patterns", "confidence", enums.NlpConfidence),
    ("entity_ruler_patterns", "status", enums.ConfigStatus),
    ("escalation_tiers", "context_scope", enums.ContextScope),
    ("escalation_tiers", "status", enums.ConfigStatus),
    ("golden_set", "target_stage", enums.Stage),
]


@pytest.mark.parametrize("table", TABLES)
def test_a_complete_row_is_accepted_by_every_table(rows: Rows, table: str) -> None:
    rows.insert(table)
    count = rows.conn.execute(text(f"select count(*) from {table}")).scalar_one()
    assert count >= 1


@pytest.mark.parametrize("table,column,enum", ENUM_COLUMNS)
def test_the_database_allows_exactly_the_values_the_code_knows_for_each_enum_column(
    conn: Connection, table: str, column: str, enum: type[StrEnum]
) -> None:
    definition = conn.execute(
        text("select pg_get_constraintdef(oid) from pg_constraint where conname = :name"),
        {"name": f"ck_{table}_{column}"},
    ).scalar_one()
    assert set(re.findall(r"'([^']+)'", definition)) == {member.value for member in enum}


@pytest.mark.parametrize(
    "table,column,value",
    [
        ("llm_calls", "outcome", "slow"),
        ("llm_calls", "outcome", "OK"),
        ("prompts", "kind", "summary"),
        ("prompts", "status", "live"),
        ("entity_ruler_patterns", "confidence", "medium"),
        ("entity_ruler_patterns", "status", "archived"),
        ("escalation_tiers", "context_scope", "document"),
        ("escalation_tiers", "status", "pending"),
        ("golden_set", "target_stage", "judge"),
        ("runs", "status", "COMPLETED"),
        ("jobs", "status", ""),
        ("tokens", "classification", "person"),
    ],
)
def test_a_value_outside_the_enum_is_rejected_by_the_named_check(
    rows: Rows, table: str, column: str, value: str
) -> None:
    with pytest.raises(IntegrityError, match=f"ck_{table}_{column}"):
        rows.insert(table, **{column: value})


@pytest.mark.parametrize(
    "table,column",
    [
        ("documents", "created_at"),
        ("runs", "source_text"),
        ("runs", "text_sha256"),
        ("runs", "ruleset_version"),
        ("runs", "ladder_version"),
        ("jobs", "run_id"),
        ("jobs", "created_at"),
        ("tokens", "text"),
        ("tokens", "page_number"),
        ("tokens", "nlp_confidence"),
        ("tokens", "tier"),
        ("llm_calls", "prompt_id"),
        ("llm_calls", "latency_ms"),
        ("llm_calls", "outcome"),
        ("llm_traces", "request"),
        ("prompts", "template"),
        ("prompts", "created_by"),
        ("entity_ruler_patterns", "pattern"),
        ("escalation_tiers", "accept_threshold"),
        ("golden_set", "expected"),
    ],
)
def test_a_row_missing_a_required_value_is_rejected(rows: Rows, table: str, column: str) -> None:
    with pytest.raises(IntegrityError, match="not-null"):
        rows.insert(table, **{column: null()})


@pytest.mark.parametrize(
    "table,column",
    [
        ("jobs", "run_id"),
        ("tokens", "run_id"),
        ("tokens", "llm_call_id"),
        ("llm_calls", "job_id"),
        ("llm_calls", "prompt_id"),
        ("llm_traces", "llm_call_id"),
        ("escalation_tiers", "prompt_id"),
    ],
)
def test_a_row_pointing_at_a_parent_that_does_not_exist_is_rejected(
    rows: Rows, table: str, column: str
) -> None:
    with pytest.raises(IntegrityError, match="foreign key"):
        rows.insert(table, **{column: uuid4()})


@pytest.mark.parametrize(
    "table,columns",
    [
        ("tokens", ["classification", "confidence", "reasoning", "llm_call_id", "classified_at"]),
        ("jobs", ["checkpoint", "lease_owner", "lease_expires_at", "started_at", "ended_at"]),
        ("escalation_tiers", ["model", "prompt_id"]),
        ("runs", ["total_tokens", "completed_at"]),
        ("llm_calls", ["error"]),
    ],
)
def test_values_that_are_only_known_later_may_be_left_empty(
    rows: Rows, table: str, columns: list[str]
) -> None:
    rows.insert(table, **dict.fromkeys(columns))


@pytest.mark.parametrize("start,end", [(9, 3), (0, 0), (7, 6)])
def test_a_token_span_must_run_forwards(rows: Rows, start: int, end: int) -> None:
    with pytest.raises(IntegrityError, match="ck_tokens_offsets"):
        rows.insert("tokens", char_start=start, char_end=end)


@pytest.mark.parametrize("referenced_by", ["llm_calls", "escalation_tiers"])
def test_a_prompt_that_calls_or_tiers_refer_to_cannot_be_deleted(
    rows: Rows, referenced_by: str
) -> None:
    rows.insert(referenced_by)
    with pytest.raises(IntegrityError, match="foreign key"):
        rows.conn.execute(t.prompts.delete().where(t.prompts.c.id == rows.prompt))


def test_deleting_a_run_takes_its_jobs_tokens_calls_and_traces_with_it(rows: Rows) -> None:
    rows.insert("llm_traces")
    rows.insert("tokens", llm_call_id=rows.call)
    rows.conn.execute(t.runs.delete().where(t.runs.c.id == rows.run))
    for table in ("runs", "jobs", "tokens", "llm_calls", "llm_traces"):
        assert rows.conn.execute(text(f"select count(*) from {table}")).scalar_one() == 0, table
    assert rows.conn.execute(text("select count(*) from prompts")).scalar_one() == 1


def test_an_llm_call_has_at_most_one_trace(rows: Rows) -> None:
    rows.insert("llm_traces")
    with pytest.raises(IntegrityError, match="llm_traces_pkey"):
        rows.insert("llm_traces")


def test_the_same_tier_level_may_exist_in_every_ladder_version_but_once_in_each(
    rows: Rows,
) -> None:
    rows.insert("escalation_tiers", ladder_version=1, level=1)
    rows.insert("escalation_tiers", ladder_version=2, level=1)
    with pytest.raises(IntegrityError, match="uq_escalation_tiers_version_level"):
        rows.insert("escalation_tiers", ladder_version=2, level=1)


def test_a_prompt_name_may_have_many_draft_and_retired_versions_beside_its_active_one(
    rows: Rows,
) -> None:
    statuses = ["retired", "retired", "active", "draft", "draft"]
    for version, status in enumerate(statuses, start=1):
        rows.insert("prompts", version=version, status=status)
    with pytest.raises(IntegrityError, match="uq_prompts_one_active"):
        rows.conn.execute(
            t.prompts.update().where(t.prompts.c.version == 4).values(status="active")
        )


def test_rows_inserted_without_an_id_each_get_their_own(rows: Rows) -> None:
    for start in (0, 10, 20):
        rows.insert("tokens", char_start=start, char_end=start + 5)
    ids = list(rows.conn.execute(select(t.tokens.c.id)).scalars())
    assert len(set(ids)) == 3 and all(isinstance(value, UUID) for value in ids)


def test_a_new_job_row_starts_with_zero_attempts_unless_told_otherwise(rows: Rows) -> None:
    rows.insert("jobs")
    attempts = rows.conn.execute(
        select(t.jobs.c.attempts).where(t.jobs.c.stage == "classification")
    ).scalar_one()
    assert attempts == 0


def test_configuration_rows_are_stamped_with_their_creation_time_by_the_database(
    rows: Rows,
) -> None:
    for table in ("prompts", "entity_ruler_patterns", "golden_set"):
        rows.insert(table)
    database_now = rows.conn.execute(text("select now()")).scalar_one()
    for stamped in (t.entity_ruler_patterns, t.golden_set):
        assert rows.conn.execute(select(stamped.c.created_at)).scalar_one() == database_now
    created = rows.conn.execute(
        select(t.prompts.c.created_at).where(t.prompts.c.name == "judge_v1")
    ).scalar_one()
    assert created == database_now


def test_timestamps_keep_the_instant_whatever_time_zone_they_were_written_in(
    rows: Rows,
) -> None:
    tokyo = timezone(timedelta(hours=9))
    written = datetime(2026, 12, 10, 6, 30, tzinfo=tokyo)
    rows.insert("jobs", created_at=written)
    stored = rows.conn.execute(
        select(t.jobs.c.created_at).where(t.jobs.c.stage == "classification")
    ).scalar_one()
    assert stored.tzinfo is not None
    assert stored == datetime(2026, 12, 9, 21, 30, tzinfo=UTC)


def test_structured_json_columns_return_what_was_stored(rows: Rows) -> None:
    pattern = [{"LOWER": {"IN": ["st", "st."]}}, {"IS_TITLE": True, "OP": "+"}, {"TEXT": "Zoë"}]
    expected = {"entities": [{"text": "Zoë", "char_start": 0, "char_end": 3}], "n": 1.5}
    rows.insert("entity_ruler_patterns", pattern=pattern)
    rows.insert("golden_set", expected=expected)
    assert rows.conn.execute(select(t.entity_ruler_patterns.c.pattern)).scalar_one() == pattern
    assert rows.conn.execute(select(t.golden_set.c.expected)).scalar_one() == expected
