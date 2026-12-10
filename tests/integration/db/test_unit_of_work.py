"""One unit of work is one transaction: everything in it is kept, or nothing is."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError, StatementError

from docpipe.application.submission import SubmitDocument
from docpipe.domain.enums import JobStatus, LlmOutcome, PromptKind, RunStatus, Stage
from docpipe.domain.records import NewLlmCall, NewRun
from docpipe.infrastructure.db.uow import SqlTransaction, SqlUnitOfWork
from tests.support.db import NOW
from tests.support.db_extra import count_rows, entity, job_of, later, submit
from tests.support.fakes import FakeClock

EVERY_TABLE = [
    "documents", "runs", "jobs", "tokens", "llm_calls", "llm_traces",
    "prompts", "entity_ruler_patterns", "escalation_tiers", "golden_set",
]  # fmt: skip
LOCK_DOCUMENT = text("select id from documents where id = 'doc-1' for update nowait")


def counts(engine: Engine) -> dict[str, int]:
    return {table: count_rows(engine, table) for table in EVERY_TABLE}


def new_run(document_id: str = "doc-1", run_number: int = 1) -> NewRun:
    return NewRun(
        document_id=document_id, run_number=run_number, source_text="Text.", text_sha256="0" * 64,
        size_bytes=5, ruleset_version=1, ladder_version=1, created_at=NOW,
    )  # fmt: skip


def call_for(job_id: UUID, prompt_id: UUID) -> NewLlmCall:
    return NewLlmCall(
        job_id=job_id, tier=1, provider="stub", model="m", prompt_id=prompt_id, input_tokens=1,
        output_tokens=1, latency_ms=1, outcome=LlmOutcome.OK, error=None, created_at=NOW,
    )  # fmt: skip


def write_a_whole_pipeline_pass(tx: SqlTransaction) -> UUID:
    """Touch every repository: document, run, job, tokens, an LLM call and a config draft."""
    tx.documents.create("doc-1", NOW)
    run = tx.runs.create(new_run())
    tx.documents.set_current_run("doc-1", run.id)
    job = tx.jobs.create(run.id, Stage.CLASSIFICATION, NOW)
    tx.tokens.insert_extracted(run.id, [entity(0), entity(10)])
    prompt = tx.config.create_prompt_draft("classify_v1", PromptKind.CLASSIFICATION, "N", "ana")
    tx.llm_calls.record(call_for(job.id, prompt.id), {"tokens": []}, {"results": []})
    tx.runs.add_progress(run.id, 2, 0)
    return run.id


def test_work_is_invisible_to_other_connections_until_the_block_ends(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    before = counts(clean_db)
    with seeded.begin() as tx:
        write_a_whole_pipeline_pass(tx)
        assert counts(clean_db) == before
    after = counts(clean_db)
    assert (after["documents"], after["runs"], after["jobs"], after["tokens"]) == (1, 1, 1, 2)
    assert (after["llm_calls"], after["llm_traces"]) == (1, 1)
    assert after["prompts"] == before["prompts"] + 1


def test_an_error_in_the_block_discards_what_every_repository_wrote(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    before = counts(clean_db)
    with pytest.raises(RuntimeError), seeded.begin() as tx:
        write_a_whole_pipeline_pass(tx)
        raise RuntimeError("crash after the last write")
    assert counts(clean_db) == before


def test_the_error_that_ended_the_block_reaches_the_caller_unchanged(
    seeded: SqlUnitOfWork,
) -> None:
    crash = KeyError("the original error")
    with pytest.raises(KeyError) as caught, seeded.begin() as tx:
        tx.documents.create("doc-1", NOW)
        raise crash
    assert caught.value is crash


def test_repositories_of_one_unit_of_work_see_each_others_uncommitted_writes(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        run_id = write_a_whole_pipeline_pass(tx)
        document = tx.documents.get("doc-1")
        assert document is not None and document.current_run_id == run_id
        assert [job.stage for job in tx.jobs.for_run(run_id)] == [Stage.CLASSIFICATION]
        assert tx.tokens.count(run_id) == 2
        assert tx.runs.get(run_id).processed_count == 2
        listed, total = tx.runs.current(limit=5, offset=0)
        assert total == 1 and listed[0].id == run_id


def test_a_database_error_discards_the_earlier_writes_of_the_same_block(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    before = counts(clean_db)
    with pytest.raises(IntegrityError), seeded.begin() as tx:
        run_id = write_a_whole_pipeline_pass(tx)
        tx.jobs.create(run_id, Stage.CLASSIFICATION, later(1))
    assert counts(clean_db) == before


def test_the_next_unit_of_work_starts_clean_after_one_that_failed(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    for _ in range(3):
        with pytest.raises(IntegrityError), seeded.begin() as tx:
            tx.documents.create("doc-1", NOW)
            tx.runs.create(new_run("ghost"))
    with seeded.begin() as tx:
        run_id = write_a_whole_pipeline_pass(tx)
    assert count_rows(clean_db, "runs") == 1
    assert job_of(seeded, run_id, Stage.CLASSIFICATION).status is JobStatus.PENDING


def test_two_units_of_work_open_at_once_are_committed_and_rolled_back_independently(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    with seeded.begin() as kept:
        kept.documents.create("kept", NOW)
        with pytest.raises(RuntimeError), seeded.begin() as dropped:
            dropped.documents.create("dropped", NOW)
            assert dropped.documents.get("kept") is None, "not committed yet"
            raise RuntimeError("only this one fails")
    with clean_db.connect() as connection:
        ids = list(connection.execute(text("select id from documents")).scalars())
    assert ids == ["kept"]


def test_row_locks_are_released_when_the_block_fails(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    submit(seeded)
    with pytest.raises(RuntimeError), seeded.begin() as tx:
        assert tx.documents.lock("doc-1") is not None
        raise RuntimeError("crash while holding the document")
    with clean_db.connect() as connection:
        assert connection.execute(LOCK_DOCUMENT).scalar_one() == "doc-1"


def test_an_llm_call_whose_trace_cannot_be_stored_is_not_stored_either(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    run = submit(seeded)
    job_id = job_of(seeded, run.id).id
    unserialisable: dict[str, object] = {"tokens": {1, 2, 3}}
    with pytest.raises((StatementError, TypeError)), seeded.begin() as tx:
        prompt_id = tx.config.active_prompt("classify_v1").id
        tx.llm_calls.record(call_for(job_id, prompt_id), unserialisable, {})
    assert (count_rows(clean_db, "llm_calls"), count_rows(clean_db, "llm_traces")) == (0, 0)


def test_a_submission_that_cannot_find_configuration_leaves_no_document_behind(
    uow: SqlUnitOfWork, clean_db: Engine
) -> None:
    with pytest.raises(LookupError, match="no active ruleset"):
        SubmitDocument(uow, FakeClock(NOW)).execute("doc-1", "Some text.")
    assert counts(clean_db) == dict.fromkeys(EVERY_TABLE, 0)


def test_a_rerun_that_fails_halfway_leaves_the_old_run_current_and_complete(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    old = submit(seeded, body="Version 1.")
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(old.id, [entity(0), entity(10)])
        tx.connection.execute(text("update escalation_tiers set status = 'retired'"))
    before = counts(clean_db)

    with pytest.raises(LookupError, match="no active ladder"):
        submit(seeded, body="Version 2.", at=later(5))

    assert counts(clean_db) == before
    with seeded.begin() as tx:
        document = tx.documents.get("doc-1")
        assert document is not None and document.current_run_id == old.id
        assert tx.runs.get(old.id).status is RunStatus.PENDING
        assert tx.tokens.count(old.id) == 2
    assert job_of(seeded, old.id).status is JobStatus.PENDING


def test_a_claim_and_the_work_recorded_under_it_are_committed_together_or_not_at_all(
    seeded: SqlUnitOfWork,
) -> None:
    run = submit(seeded)
    job_id = job_of(seeded, run.id).id
    with pytest.raises(IntegrityError), seeded.begin() as tx:
        assert tx.jobs.claim(job_id, "w1", NOW, 15) is not None
        tx.tokens.insert_extracted(run.id, [entity(0)])
        tx.jobs.set_checkpoint(job_id, 5)
        tx.tokens.insert_extracted(uuid4(), [entity(0)])
    job = job_of(seeded, run.id)
    assert (job.status, job.attempts, job.checkpoint) == (JobStatus.PENDING, 0, None)
    with seeded.begin() as tx:
        assert tx.tokens.count(run.id) == 0
