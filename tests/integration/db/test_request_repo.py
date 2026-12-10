"""Requests: one row per incoming request, naming its file and where it came from."""

from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from docpipe.domain.enums import RequestSource, RunStatus
from docpipe.domain.records import NewRequest
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_document, add_run


def new_request(
    run_id: UUID, source: RequestSource = RequestSource.API, **overrides: object
) -> NewRequest:
    request_id = uuid4()
    values: dict[str, object] = {
        "id": request_id,
        "document_id": "doc-1",
        "run_id": run_id,
        "file_name": f"{request_id}.json",
        "source": source,
        "received_at": NOW,
    }
    return NewRequest.model_validate({**values, **overrides})


def run_with_status(uow: SqlUnitOfWork, status: str, document_id: str = "doc-1") -> UUID:
    with uow.begin() as tx:
        add_document(tx.connection, document_id)
        return add_run(tx.connection, document_id, status=status)


def test_a_request_is_added_once(uow: SqlUnitOfWork) -> None:
    run_id = run_with_status(uow, "pending")
    request = new_request(run_id)
    with uow.begin() as tx:
        assert tx.requests.add(request) is True
        assert tx.requests.add(request) is False
        stored = tx.requests.get(request.id)
    assert stored.file_name == request.file_name and stored.source is RequestSource.API
    assert stored.run_id == run_id and stored.file_deleted_at is None


def test_known_ids_are_the_ids_that_have_a_row(uow: SqlUnitOfWork) -> None:
    run_id = run_with_status(uow, "pending")
    stored = new_request(run_id)
    with uow.begin() as tx:
        tx.requests.add(stored)
        assert tx.requests.known_ids([stored.id, uuid4()]) == {stored.id}
        assert tx.requests.known_ids([]) == set()


def test_files_for_a_status_skip_deleted_files_and_other_statuses(uow: SqlUnitOfWork) -> None:
    done = run_with_status(uow, "completed")
    busy = run_with_status(uow, "classifying", "doc-2")
    first, second = new_request(done), new_request(done, RequestSource.REPLAY)
    other = new_request(busy, document_id="doc-2")
    with uow.begin() as tx:
        for item in (first, second, other):
            tx.requests.add(item)
        tx.requests.mark_deleted([second.id], NOW + timedelta(minutes=1))
        found = tx.requests.files_for_status(RunStatus.COMPLETED)
        assert [item.id for item in found] == [first.id]
        assert tx.requests.files_for_status(RunStatus.CLASSIFYING)[0].id == other.id
        assert tx.requests.get(second.id).file_deleted_at == NOW + timedelta(minutes=1)


def test_deleting_the_document_deletes_its_requests(uow: SqlUnitOfWork) -> None:
    run_id = run_with_status(uow, "pending")
    request = new_request(run_id)
    with uow.begin() as tx:
        tx.requests.add(request)
        tx.connection.execute(text("delete from documents where id = 'doc-1'"))
        assert tx.requests.known_ids([request.id]) == set()


def test_a_source_outside_the_list_is_refused_by_the_database(uow: SqlUnitOfWork) -> None:
    run_id = run_with_status(uow, "pending")
    with pytest.raises(IntegrityError), uow.begin() as tx:
        tx.connection.execute(
            text(
                "insert into requests (id, document_id, run_id, file_name, source, received_at)"
                " values (gen_random_uuid(), 'doc-1', :run, 'x.json', 'email', now())"
            ),
            {"run": run_id},
        )
