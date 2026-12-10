"""Submitting a document: first run, same text, retry of failures, full rerun."""

from concurrent.futures import ThreadPoolExecutor
from typing import cast
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from docpipe.application.submission import SubmitAction, SubmitDocument
from docpipe.domain.enums import JobStatus, RunStatus, Stage
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import add_job, add_llm_call, add_token
from tests.support.db_extra import give_up_on_locks_quickly, wait_until_blocked
from tests.support.fakes import FakeClock

TEXT = "John Smith works at Acme Corp, located at 123 Main St."


@pytest.fixture
def submit(seeded: SqlUnitOfWork) -> SubmitDocument:
    return SubmitDocument(seeded, FakeClock())


def scalar(uow: SqlUnitOfWork, sql: str, **params: object) -> object:
    with uow.begin() as tx:
        return tx.connection.execute(text(sql), params).scalar_one()


def jobs_of(uow: SqlUnitOfWork, run_id: UUID) -> dict[str, str]:
    with uow.begin() as tx:
        return {job.stage.value: job.status.value for job in tx.jobs.for_run(run_id)}


def test_create_makes_run_one_with_a_pending_extraction_job(
    submit: SubmitDocument, seeded: SqlUnitOfWork
) -> None:
    result = submit.execute("doc-1", TEXT)
    assert result.action is SubmitAction.CREATE
    assert result.run.run_number == 1 and result.run.status is RunStatus.PENDING
    assert jobs_of(seeded, result.run.id) == {"extraction": "pending"}


def test_run_records_size_hash_and_pinned_config(submit: SubmitDocument) -> None:
    run = submit.execute("doc-1", "Zoë 🎉").run
    assert run.size_bytes == len("Zoë 🎉".encode()) == 9
    assert len(run.text_sha256) == 64
    assert (run.ruleset_version, run.ladder_version) == (1, 1)
    assert (run.processed_count, run.failed_count, run.total_tokens) == (0, 0, None)


def test_document_points_at_its_current_run(submit: SubmitDocument, seeded: SqlUnitOfWork) -> None:
    run = submit.execute("doc-1", TEXT).run
    current = scalar(seeded, "select current_run_id from documents where id = 'doc-1'")
    assert current == run.id


def test_source_text_is_stored_exactly(submit: SubmitDocument, seeded: SqlUnitOfWork) -> None:
    run = submit.execute("doc-1", "  Ünïcode\n\ttext\f ").run
    with seeded.begin() as tx:
        assert tx.runs.source_text(run.id) == "  Ünïcode\n\ttext\f "


def test_same_text_returns_same_run(submit: SubmitDocument, seeded: SqlUnitOfWork) -> None:
    first = submit.execute("doc-1", TEXT)
    second = submit.execute("doc-1", TEXT)
    assert second.action is SubmitAction.RETURN and second.run.id == first.run.id
    assert scalar(seeded, "select count(*) from runs") == 1
    assert scalar(seeded, "select count(*) from jobs") == 1


def test_two_documents_get_independent_runs(submit: SubmitDocument) -> None:
    first = submit.execute("doc-1", TEXT).run
    second = submit.execute("doc-2", TEXT).run
    assert first.id != second.id and first.run_number == second.run_number == 1


def seed_progress(uow: SqlUnitOfWork, run_id: UUID) -> None:
    """Give a run some tokens, a call and a finished extraction job."""
    with uow.begin() as tx:
        conn = tx.connection
        conn.execute(text("update jobs set status = 'succeeded' where run_id = :r"), {"r": run_id})
        job_id = add_job(conn, run_id, "classification", status="running", lease_owner="w1")
        prompt_id = tx.config.active_prompt("classify_v1").id
        call_id = add_llm_call(conn, job_id, prompt_id)
        conn.execute(
            text("insert into llm_traces values (:c, '{}'::jsonb, '{}'::jsonb)"), {"c": call_id}
        )
        add_token(conn, run_id, 0, 10, status="classified", classification="PERSON",
                  llm_call_id=call_id)  # fmt: skip
        add_token(conn, run_id, 20, 29, status="pending")
        add_token(conn, run_id, 42, 53, status="failed")
        conn.execute(
            text("update runs set status = 'classifying', total_tokens = 3, processed_count = 2,"
                 " failed_count = 1 where id = :r"),
            {"r": run_id},
        )  # fmt: skip


def test_changed_text_supersedes_and_deletes_old_data(
    submit: SubmitDocument, seeded: SqlUnitOfWork
) -> None:
    old = submit.execute("doc-1", TEXT).run
    seed_progress(seeded, old.id)
    result = submit.execute("doc-1", "Entirely new text.")
    assert result.action is SubmitAction.RERUN and result.run.run_number == 2
    assert scalar(seeded, "select count(*) from tokens where run_id = :r", r=old.id) == 0
    assert scalar(seeded, "select count(*) from llm_calls") == 0
    assert scalar(seeded, "select count(*) from llm_traces") == 0
    assert scalar(seeded, "select status from runs where id = :r", r=old.id) == "superseded"
    assert jobs_of(seeded, old.id) == {"extraction": "succeeded", "classification": "cancelled"}
    assert jobs_of(seeded, result.run.id) == {"extraction": "pending"}
    assert scalar(seeded, "select current_run_id from documents") == result.run.id


def test_force_reruns_identical_text(submit: SubmitDocument) -> None:
    first = submit.execute("doc-1", TEXT).run
    forced = submit.execute("doc-1", TEXT, force=True)
    assert forced.action is SubmitAction.RERUN
    assert forced.run.id != first.id and forced.run.run_number == 2


def test_old_run_row_is_kept_as_history(submit: SubmitDocument, seeded: SqlUnitOfWork) -> None:
    submit.execute("doc-1", TEXT)
    submit.execute("doc-1", TEXT, force=True)
    submit.execute("doc-1", TEXT, force=True)
    assert scalar(seeded, "select count(*) from runs where document_id = 'doc-1'") == 3
    assert scalar(seeded, "select count(*) from runs where status = 'superseded'") == 2


def test_retry_resets_only_failed_tokens(submit: SubmitDocument, seeded: SqlUnitOfWork) -> None:
    run = submit.execute("doc-1", TEXT).run
    seed_progress(seeded, run.id)
    with seeded.begin() as tx:
        tx.connection.execute(text("update jobs set status = 'succeeded'"))
        tx.connection.execute(text("update runs set status = 'completed'"))
    result = submit.execute("doc-1", TEXT)
    assert result.action is SubmitAction.RETRY and result.run.id == run.id
    assert (result.run.processed_count, result.run.failed_count) == (1, 0)
    assert result.run.status is RunStatus.CLASSIFYING and result.run.completed_at is None
    statuses = sorted(
        row
        for row in [
            cast(str, scalar(seeded, "select status from tokens where char_start = :s", s=start))
            for start in (0, 20, 42)
        ]
    )
    assert statuses == ["classified", "pending", "pending"]
    assert jobs_of(seeded, run.id) == {"extraction": "succeeded", "classification": "pending"}


def test_retry_of_a_failed_extraction_job_requeues_it(
    submit: SubmitDocument, seeded: SqlUnitOfWork
) -> None:
    run = submit.execute("doc-1", TEXT).run
    with seeded.begin() as tx:
        tx.connection.execute(
            text("update jobs set status = 'failed', attempts = 5, last_error = 'boom'")
        )
        tx.connection.execute(text("update runs set status = 'failed'"))
    result = submit.execute("doc-1", TEXT)
    assert result.action is SubmitAction.RETRY and result.run.status is RunStatus.PENDING
    assert jobs_of(seeded, run.id) == {"extraction": "pending"}
    assert scalar(seeded, "select attempts from jobs") == 0


def test_concurrent_identical_posts_create_one_run(seeded: SqlUnitOfWork) -> None:
    def post(_: int) -> UUID:
        return SubmitDocument(seeded, FakeClock()).execute("doc-1", "same text").run.id

    with ThreadPoolExecutor(max_workers=8) as pool:
        run_ids = set(pool.map(post, range(8)))
    assert len(run_ids) == 1
    assert scalar(seeded, "select count(*) from runs") == 1
    assert scalar(seeded, "select count(*) from jobs") == 1


def test_concurrent_posts_for_different_documents_all_succeed(seeded: SqlUnitOfWork) -> None:
    def post(index: int) -> UUID:
        return SubmitDocument(seeded, FakeClock()).execute(f"doc-{index}", "text").run.id

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert len(set(pool.map(post, range(6)))) == 6


def test_job_statuses_use_enums(submit: SubmitDocument, seeded: SqlUnitOfWork) -> None:
    run = submit.execute("doc-1", TEXT).run
    with seeded.begin() as tx:
        job = tx.jobs.for_run(run.id)[0]
    assert job.stage is Stage.EXTRACTION and job.status is JobStatus.PENDING
    assert job.attempts == 0 and job.started_at is None and job.created_at is not None


@pytest.mark.parametrize("force", [True, False], ids=["rerun", "retry"])
def test_a_submission_waits_for_the_job_before_it_touches_the_run(
    submit: SubmitDocument, seeded: SqlUnitOfWork, engine: Engine, force: bool
) -> None:
    """Workers lock the job, then tokens, then the run. A submission that took the run first
    could deadlock with a worker, or requeue tokens a finishing worker never sees."""
    run = submit.execute("doc-1", TEXT).run
    with seeded.begin() as tx:
        token = add_token(tx.connection, run.id, 0)
        tx.connection.execute(text("update tokens set status='failed' where id=:i"), {"i": token})
        tx.connection.execute(text("update runs set failed_count=1 where id=:i"), {"i": run.id})
    with ThreadPoolExecutor(max_workers=1) as pool, seeded.begin() as worker:
        worker.connection.execute(
            text("select id from jobs where run_id=:r for update"), {"r": run.id}
        )
        waiting = pool.submit(submit.execute, "doc-1", TEXT, force)
        wait_until_blocked(engine)
        with engine.connect() as other:
            give_up_on_locks_quickly(other)
            other.execute(text("select id from runs where id=:i for update"), {"i": run.id})
            other.execute(text("select id from tokens where run_id=:r for update"), {"r": run.id})
    assert waiting.result(timeout=30).action in (SubmitAction.RERUN, SubmitAction.RETRY)
