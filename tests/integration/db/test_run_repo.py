"""Runs: the stored manifest, its status timestamps and its progress counters."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError, NoResultFound

from docpipe.domain.enums import RunStatus
from docpipe.domain.records import NewRun, RunRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_document, add_run
from tests.support.db_extra import later

TEXT = "Zoë Müller paid €1,200 to Société Générale.\fPage two."


def new_run(document_id: str = "doc-1", run_number: int = 1, **overrides: object) -> NewRun:
    values: dict[str, object] = {
        "document_id": document_id,
        "run_number": run_number,
        "source_text": TEXT,
        "text_sha256": "a" * 64,
        "size_bytes": len(TEXT.encode()),
        "ruleset_version": 3,
        "ladder_version": 2,
        "created_at": NOW,
    }
    return NewRun.model_validate({**values, **overrides})


def create(uow: SqlUnitOfWork, document_id: str = "doc-1", **overrides: object) -> RunRecord:
    """Create a document (if needed) and a run that becomes its current run."""
    with uow.begin() as tx:
        tx.documents.create(document_id, NOW)
        run = tx.runs.create(new_run(document_id, **overrides))  # type: ignore[arg-type]
        tx.documents.set_current_run(document_id, run.id)
        return run


def get(uow: SqlUnitOfWork, run_id: UUID) -> RunRecord:
    with uow.begin() as tx:
        return tx.runs.get(run_id)


def test_a_new_run_is_pending_with_empty_counters_and_the_given_manifest(
    uow: SqlUnitOfWork,
) -> None:
    run = create(uow)
    assert get(uow, run.id) == run
    assert (run.document_id, run.run_number, run.status) == ("doc-1", 1, RunStatus.PENDING)
    assert (run.total_tokens, run.processed_count, run.failed_count) == (None, 0, 0)
    assert (run.text_sha256, run.size_bytes) == ("a" * 64, len(TEXT.encode()))
    assert (run.ruleset_version, run.ladder_version) == (3, 2)
    assert (run.created_at, run.completed_at) == (NOW, None)


def test_the_source_text_is_read_back_character_for_character(uow: SqlUnitOfWork) -> None:
    run = create(uow)
    with uow.begin() as tx:
        assert tx.runs.source_text(run.id) == TEXT


def test_each_run_keeps_its_own_text(uow: SqlUnitOfWork) -> None:
    first = create(uow)
    second = create(uow, run_number=2, source_text="Second version.")
    with uow.begin() as tx:
        assert tx.runs.source_text(first.id) == TEXT
        assert tx.runs.source_text(second.id) == "Second version."


def test_reading_an_unknown_run_or_its_text_raises(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        with pytest.raises(NoResultFound):
            tx.runs.get(uuid4())
        with pytest.raises(NoResultFound):
            tx.runs.source_text(uuid4())


def test_a_run_cannot_be_created_for_a_document_that_does_not_exist(uow: SqlUnitOfWork) -> None:
    with pytest.raises(IntegrityError), uow.begin() as tx:
        tx.runs.create(new_run("ghost"))


def test_a_run_number_cannot_be_reused_within_a_document(uow: SqlUnitOfWork) -> None:
    create(uow)
    with pytest.raises(IntegrityError, match="uq_runs_document_run_number"), uow.begin() as tx:
        tx.runs.create(new_run(run_number=1))
    create(uow, "doc-2", run_number=1)


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.FAILED])
def test_finishing_a_run_stamps_when_it_finished(uow: SqlUnitOfWork, status: RunStatus) -> None:
    run = create(uow)
    with uow.begin() as tx:
        tx.runs.set_status(run.id, status, later(90))
    stored = get(uow, run.id)
    assert (stored.status, stored.completed_at) == (status, later(90))


@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.EXTRACTING, RunStatus.CLASSIFYING])
def test_putting_a_finished_run_back_in_progress_clears_its_finish_time(
    uow: SqlUnitOfWork, status: RunStatus
) -> None:
    run = create(uow)
    with uow.begin() as tx:
        tx.runs.set_status(run.id, RunStatus.FAILED, later(90))
        tx.runs.set_status(run.id, status, later(120))
    stored = get(uow, run.id)
    assert (stored.status, stored.completed_at) == (status, None)


@pytest.mark.parametrize("finished_at", [None, later(90)])
def test_superseding_a_run_keeps_whatever_finish_time_it_had(
    uow: SqlUnitOfWork, finished_at: datetime | None
) -> None:
    run = create(uow)
    with uow.begin() as tx:
        if finished_at is not None:
            tx.runs.set_status(run.id, RunStatus.COMPLETED, finished_at)
        tx.runs.set_status(run.id, RunStatus.SUPERSEDED, later(500))
    stored = get(uow, run.id)
    assert (stored.status, stored.completed_at) == (RunStatus.SUPERSEDED, finished_at)


def test_a_status_change_touches_only_that_run(uow: SqlUnitOfWork) -> None:
    first, second = create(uow, "doc-1"), create(uow, "doc-2")
    with uow.begin() as tx:
        tx.runs.set_status(first.id, RunStatus.COMPLETED, later(5))
    assert get(uow, second.id) == second


def test_total_tokens_is_set_and_can_be_corrected(uow: SqlUnitOfWork) -> None:
    run = create(uow)
    with uow.begin() as tx:
        tx.runs.set_total_tokens(run.id, 250)
        assert tx.runs.get(run.id).total_tokens == 250
        tx.runs.set_total_tokens(run.id, 0)
    assert get(uow, run.id).total_tokens == 0


def test_progress_accumulates_across_batches(uow: SqlUnitOfWork) -> None:
    run = create(uow)
    for processed, failed in [(20, 0), (20, 3), (5, 5)]:
        with uow.begin() as tx:
            tx.runs.add_progress(run.id, processed, failed)
    stored = get(uow, run.id)
    assert (stored.processed_count, stored.failed_count) == (45, 8)


def test_progress_of_one_run_does_not_leak_into_another(uow: SqlUnitOfWork) -> None:
    first, second = create(uow, "doc-1"), create(uow, "doc-2")
    with uow.begin() as tx:
        tx.runs.add_progress(first.id, 7, 1)
    assert (get(uow, second.id).processed_count, get(uow, second.id).failed_count) == (0, 0)


def test_tokens_sent_back_for_retry_are_no_longer_processed_or_failed(
    uow: SqlUnitOfWork,
) -> None:
    run = create(uow)
    with uow.begin() as tx:
        tx.runs.add_progress(run.id, 40, 6)
        tx.runs.subtract_failed(run.id, 6)
    stored = get(uow, run.id)
    assert (stored.processed_count, stored.failed_count) == (34, 0)


def test_concurrent_batches_never_lose_a_progress_update(uow: SqlUnitOfWork) -> None:
    run = create(uow)

    def report(batch: int) -> None:
        with uow.begin() as tx:
            tx.runs.add_progress(run.id, processed=3, failed=batch % 2)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(report, range(40)))

    stored = get(uow, run.id)
    assert (stored.processed_count, stored.failed_count) == (120, 20)


def test_progress_written_in_a_failed_transaction_is_not_counted(uow: SqlUnitOfWork) -> None:
    run = create(uow)
    with pytest.raises(RuntimeError), uow.begin() as tx:
        tx.runs.add_progress(run.id, 20, 0)
        tx.runs.set_status(run.id, RunStatus.COMPLETED, later(9))
        raise RuntimeError("batch failed after counting")
    assert get(uow, run.id) == run


def test_the_current_runs_are_listed_newest_first_with_ties_broken_by_document_id(
    uow: SqlUnitOfWork,
) -> None:
    create(uow, "doc-b", created_at=later(10))
    create(uow, "doc-old", created_at=NOW)
    create(uow, "doc-a", created_at=later(10))
    create(uow, "doc-new", created_at=later(99))
    with uow.begin() as tx:
        runs, total = tx.runs.current(limit=10, offset=0)
    assert total == 4
    assert [run.document_id for run in runs] == ["doc-new", "doc-a", "doc-b", "doc-old"]


def test_listing_pages_through_every_current_run_exactly_once(uow: SqlUnitOfWork) -> None:
    for index in range(7):
        create(uow, f"doc-{index}", created_at=later(index))
    seen: list[str] = []
    with uow.begin() as tx:
        for offset in (0, 3, 6, 9):
            runs, total = tx.runs.current(limit=3, offset=offset)
            assert total == 7 and len(runs) <= 3
            seen.extend(run.document_id for run in runs)
    assert seen == [f"doc-{index}" for index in (6, 5, 4, 3, 2, 1, 0)]


def test_only_the_run_a_document_points_at_is_listed(uow: SqlUnitOfWork) -> None:
    old = create(uow)
    new = create(uow, run_number=2, created_at=later(60))
    with uow.begin() as tx:
        tx.runs.set_status(old.id, RunStatus.SUPERSEDED, later(60))
        runs, total = tx.runs.current(limit=10, offset=0)
    assert total == 1 and [run.id for run in runs] == [new.id]
    assert get(uow, old.id).status is RunStatus.SUPERSEDED, "the old run is kept as history"


def test_a_document_without_a_current_run_is_not_listed(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        add_document(tx.connection, "orphan")
        add_run(tx.connection, "orphan")
        assert tx.runs.current(limit=10, offset=0) == ([], 0)


def test_the_listing_reflects_live_status_and_progress(uow: SqlUnitOfWork) -> None:
    run = create(uow)
    with uow.begin() as tx:
        tx.runs.set_total_tokens(run.id, 10)
        tx.runs.add_progress(run.id, 4, 1)
        tx.runs.set_status(run.id, RunStatus.CLASSIFYING, later(1))
        (listed,), _ = tx.runs.current(limit=1, offset=0)
    assert (listed.status, listed.total_tokens) == (RunStatus.CLASSIFYING, 10)
    assert (listed.processed_count, listed.failed_count) == (4, 1)
