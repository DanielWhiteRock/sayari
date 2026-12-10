"""Documents point at one current run; a rerun moves the pointer and retires the old run."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError, OperationalError

from docpipe.domain.enums import JobStatus, RunStatus, Stage
from docpipe.domain.records import TokenFilter
from docpipe.infrastructure.db.metrics import read_metrics
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_job, add_llm_call, add_prompt, add_run, add_token
from tests.support.db_extra import (
    LEASE,
    claim,
    claimable,
    count_rows,
    entity,
    give_up_on_locks_quickly,
    job_of,
    later,
    submit,
)

LOCK_ROW = text("select id from documents where id = 'doc-1' for update nowait")


def served(uow: SqlUnitOfWork, document_id: str | None = "doc-1") -> list[tuple[UUID, int]]:
    """(run id, char_start) of every token the query serves for a document."""
    with uow.begin() as tx:
        page = tx.tokens.query(TokenFilter(document_id=document_id, limit=500))
    assert page.total == len(page.items)
    return [(item.run_id, item.char_start) for item in page.items]


def test_an_unknown_document_reads_and_locks_as_nothing(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        assert tx.documents.get("nope") is None
        assert tx.documents.lock("nope") is None


def test_a_new_document_has_no_current_run(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        tx.documents.create("doc-1", NOW)
        document = tx.documents.get("doc-1")
    assert document is not None
    assert (document.id, document.current_run_id, document.created_at) == ("doc-1", None, NOW)


def test_creating_a_document_again_keeps_its_first_creation_time_and_current_run(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    run = submit(seeded)
    with seeded.begin() as tx:
        tx.documents.create("doc-1", later(3600))
        document = tx.documents.lock("doc-1")
    assert document is not None
    assert (document.created_at, document.current_run_id) == (NOW, run.id)
    assert count_rows(clean_db, "documents") == 1


def test_a_locked_document_cannot_be_locked_by_another_connection_until_the_end(
    uow: SqlUnitOfWork, clean_db: Engine
) -> None:
    with uow.begin() as tx:
        tx.documents.create("doc-1", NOW)
    with uow.begin() as holder:
        assert holder.documents.lock("doc-1") is not None
        with clean_db.connect() as other, pytest.raises(OperationalError, match="lock"):
            other.execute(LOCK_ROW)
    with clean_db.connect() as other:
        assert other.execute(LOCK_ROW).scalar_one() == "doc-1"


def test_reading_a_document_does_not_wait_for_whoever_holds_its_lock(
    uow: SqlUnitOfWork,
) -> None:
    with uow.begin() as tx:
        tx.documents.create("doc-1", NOW)
    with uow.begin() as holder, uow.begin() as reader:
        holder.documents.lock("doc-1")
        give_up_on_locks_quickly(reader.connection)
        assert reader.documents.get("doc-1") is not None


def test_pointing_a_document_at_a_run_that_does_not_exist_fails_and_changes_nothing(
    seeded: SqlUnitOfWork,
) -> None:
    run = submit(seeded)
    with pytest.raises(IntegrityError, match="fk_documents_current_run"), seeded.begin() as tx:
        tx.documents.set_current_run("doc-1", uuid4())
    with seeded.begin() as tx:
        document = tx.documents.get("doc-1")
    assert document is not None and document.current_run_id == run.id


def test_the_run_a_document_points_at_cannot_be_deleted_from_under_it(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    run = submit(seeded)
    with pytest.raises(IntegrityError, match="fk_documents_current_run"), seeded.begin() as tx:
        tx.connection.execute(text("delete from runs where id = :id"), {"id": run.id})
    assert count_rows(clean_db, "runs") == 1


def test_deleting_a_document_removes_everything_stored_for_it_and_nothing_else(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    gone, kept = submit(seeded, "doc-1"), submit(seeded, "doc-2")
    with seeded.begin() as tx:
        conn = tx.connection
        for run in (gone, kept):
            job_id = add_job(conn, run.id, "classification", status="running")
            call_id = add_llm_call(conn, job_id, add_prompt(conn, f"p-{run.document_id}"))
            conn.execute(text("insert into llm_traces values (:id, '{}', '{}')"), {"id": call_id})
            add_token(conn, run.id, llm_call_id=call_id)
        conn.execute(text("delete from documents where id = 'doc-1'"))
    for table in ("documents", "runs", "tokens", "llm_calls", "llm_traces"):
        assert count_rows(clean_db, table) == 1, table
    assert count_rows(clean_db, "jobs") == 2


def test_each_rerun_gets_the_next_run_number_and_becomes_the_only_current_run(
    seeded: SqlUnitOfWork,
) -> None:
    runs = [submit(seeded, body=f"Version {number}.", at=later(number)) for number in (1, 2, 3)]
    assert [run.run_number for run in runs] == [1, 2, 3]
    with seeded.begin() as tx:
        listed, total = tx.runs.current(limit=10, offset=0)
        document = tx.documents.get("doc-1")
        statuses = [tx.runs.get(run.id).status for run in runs]
    assert total == 1 and listed[0].id == runs[2].id
    assert document is not None and document.current_run_id == runs[2].id
    assert statuses == [RunStatus.SUPERSEDED, RunStatus.SUPERSEDED, RunStatus.PENDING]


def test_after_a_rerun_only_the_new_runs_job_is_in_the_queue(seeded: SqlUnitOfWork) -> None:
    old = submit(seeded, body="Version 1.")
    old_job = job_of(seeded, old.id)
    new = submit(seeded, body="Version 2.", at=later(5))
    assert claimable(seeded, later(10_000)) == [job_of(seeded, new.id).id]
    assert claim(seeded, old_job.id, "w1", later(10_000)) is None
    assert job_of(seeded, old.id).status is JobStatus.CANCELLED


def test_a_rerun_takes_the_job_away_from_the_worker_that_was_running_the_old_run(
    seeded: SqlUnitOfWork,
) -> None:
    old = submit(seeded, body="Version 1.")
    old_job = job_of(seeded, old.id)
    claim(seeded, old_job.id, "w1")
    submit(seeded, body="Version 2.", at=later(5))
    with seeded.begin() as tx:
        assert tx.jobs.heartbeat(old_job.id, "w1", later(6), LEASE) is False
    stopped = job_of(seeded, old.id)
    assert (stopped.status, stopped.lease_owner, stopped.ended_at) == (
        JobStatus.CANCELLED,
        None,
        later(5),
    )


def test_a_rerun_discards_the_old_runs_tokens_and_serves_only_new_ones(
    seeded: SqlUnitOfWork,
) -> None:
    old = submit(seeded, body="Version 1.")
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(old.id, [entity(0), entity(10), entity(20)])
    new = submit(seeded, body="Version 2.", at=later(5))
    assert served(seeded) == []
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(new.id, [entity(0), entity(50)])
        assert tx.tokens.count(old.id) == 0
    assert served(seeded) == [(new.id, 0), (new.id, 50)]


def test_tokens_still_stored_for_a_run_that_is_no_longer_current_are_not_served(
    seeded: SqlUnitOfWork,
) -> None:
    first = submit(seeded)
    with seeded.begin() as tx:
        conn = tx.connection
        tx.tokens.insert_extracted(first.id, [entity(0), entity(10)])
        second = add_run(conn, run_number=2, created_at=later(5))
        tx.tokens.insert_extracted(second, [entity(0), entity(30), entity(60)])
        tx.documents.set_current_run("doc-1", second)
    assert served(seeded) == [(second, 0), (second, 30), (second, 60)]
    assert served(seeded, document_id=None) == served(seeded)
    with seeded.begin() as tx:
        assert tx.tokens.count(first.id) == 2, "the rows exist; they are just not current"
        assert read_metrics(tx.connection, later(9)).tokens.by_status == {"pending": 3}


def test_moving_the_pointer_back_serves_the_earlier_runs_tokens_again(
    seeded: SqlUnitOfWork,
) -> None:
    first = submit(seeded)
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(first.id, [entity(0)])
        second = add_run(tx.connection, run_number=2)
        tx.documents.set_current_run("doc-1", second)
    assert served(seeded) == []
    with seeded.begin() as tx:
        tx.documents.set_current_run("doc-1", first.id)
    assert served(seeded) == [(first.id, 0)]


def test_a_rerun_of_one_document_leaves_another_documents_run_and_tokens_alone(
    seeded: SqlUnitOfWork,
) -> None:
    other = submit(seeded, "doc-2")
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(other.id, [entity(0), entity(10)])
    submit(seeded, body="Version 1.")
    submit(seeded, body="Version 2.", at=later(5))
    assert served(seeded, "doc-2") == [(other.id, 0), (other.id, 10)]
    with seeded.begin() as tx:
        assert tx.runs.get(other.id) == other
        assert job_of(seeded, other.id, Stage.EXTRACTION).status is JobStatus.PENDING


def test_a_forced_rerun_of_identical_text_also_starts_from_no_tokens(
    seeded: SqlUnitOfWork,
) -> None:
    old = submit(seeded)
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(old.id, [entity(0)])
        tx.runs.set_total_tokens(old.id, 1)
        tx.runs.add_progress(old.id, 1, 0)
    new = submit(seeded, at=later(5), force=True)
    assert new.id != old.id and new.text_sha256 == old.text_sha256
    assert (new.total_tokens, new.processed_count, new.failed_count) == (None, 0, 0)
    assert served(seeded) == []
