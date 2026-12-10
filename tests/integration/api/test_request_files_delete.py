"""DELETE /admin/request-files removes the request copies of finished runs, and only those."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import ADMIN_TOKEN, Process
from tests.support.api_extra import error_of, submit
from tests.support.classification import rows

ADMIN = {"X-Admin-Token": ADMIN_TOKEN}


def files_in(folder: Path) -> set[str]:
    return {path.name for path in folder.glob("*.json")}


def delete(client: TestClient, status: str | None = None) -> dict[str, object]:
    params = {} if status is None else {"status": status}
    response = client.delete("/admin/request-files", params=params, headers=ADMIN)
    assert response.status_code == 200, response.text
    return dict(response.json())


def test_without_the_admin_token_nothing_is_deleted(
    client: TestClient, process: Process, settings: Settings
) -> None:
    process("doc-1")
    assert client.delete("/admin/request-files").status_code == 401
    assert len(files_in(settings.requests_dir)) == 1


def test_completed_runs_lose_their_files_and_running_ones_keep_them(
    client: TestClient, process: Process, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    process("doc-1")
    submit(client, "doc-2", "Maria Lopez joined Northwind Holdings in Berlin.")
    kept = {
        str(name)
        for (name,) in rows(seeded, "select file_name from requests where document_id = 'doc-2'")
    }
    assert delete(client) == {"status": "completed", "deleted": 1}
    assert files_in(settings.requests_dir) == kept
    marked = rows(seeded, "select document_id from requests where file_deleted_at is not null")
    assert marked == [("doc-1",)]


def test_a_second_call_deletes_nothing_more(client: TestClient, process: Process) -> None:
    process("doc-1")
    assert delete(client, "completed")["deleted"] == 1
    assert delete(client, "completed")["deleted"] == 0


def test_a_superseded_run_can_be_cleaned_up(
    client: TestClient, process: Process, settings: Settings
) -> None:
    process("doc-1")
    submit(client, "doc-1", "A different text from Lisbon.", force=True)
    assert delete(client, "superseded")["deleted"] == 1
    assert len(files_in(settings.requests_dir)) == 1


@pytest.mark.parametrize("status", ["pending", "extracting", "classifying", "done", ""])
def test_a_status_that_is_not_finished_is_refused(client: TestClient, status: str) -> None:
    response = client.delete("/admin/request-files", params={"status": status}, headers=ADMIN)
    assert response.status_code == 422
    assert error_of(response)["code"] == "validation_error"


def test_a_file_already_gone_is_still_marked(
    client: TestClient, process: Process, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    process("doc-1")
    for path in settings.requests_dir.glob("*.json"):
        path.unlink()
    assert delete(client)["deleted"] == 1
    assert rows(seeded, "select count(*) from requests where file_deleted_at is null") == [(0,)]
