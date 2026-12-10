"""POST /process keeps a copy of the request and records where the run came from."""

import json
import logging
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.support.api_extra import error_of, submit
from tests.support.classification import rows

TEXT = "John Smith works at Acme Corp, located at 123 Main St."


def requests_of(uow: SqlUnitOfWork) -> list[tuple[object, ...]]:
    return rows(
        uow,
        "select id, run_id, file_name, source, file_deleted_at from requests order by received_at",
    )


def test_a_request_is_kept_as_a_file_and_recorded_with_its_run(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    posted = submit(client, "doc-1", TEXT, force=False)
    [(request_id, run_id, file_name, source, deleted)] = requests_of(seeded)
    assert run_id == UUID(posted["run_id"]) and source == "api" and deleted is None
    assert file_name == f"{request_id}.json"
    stored = json.loads((settings.requests_dir / str(file_name)).read_text())
    assert stored == {"document_id": "doc-1", "text": TEXT, "force": False}


def test_an_unchanged_resubmission_is_a_second_request_for_the_same_run(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    first = submit(client, "doc-1", TEXT)
    second = submit(client, "doc-1", TEXT)
    assert first["run_id"] == second["run_id"]
    found = requests_of(seeded)
    assert len(found) == 2 and {row[1] for row in found} == {UUID(first["run_id"])}
    assert len(list(settings.requests_dir.glob("*.json"))) == 2


def test_a_request_that_cannot_be_saved_is_refused_and_logged_as_critical(
    seeded: SqlUnitOfWork, settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    broken = settings.model_copy(update={"requests_dir": blocker / "requests"})
    caplog.set_level(logging.INFO)
    with TestClient(create_app(broken), raise_server_exceptions=False) as client:
        response = client.post("/process", json={"document_id": "doc-1", "text": TEXT})
    assert response.status_code == 503, response.text
    assert error_of(response)["code"] == "request_not_saved"
    assert rows(seeded, "select count(*) from documents") == [(0,)]
    critical = [record for record in caplog.records if record.levelno == logging.CRITICAL]
    assert [record.getMessage() for record in critical] == ["request file not written"]
    assert TEXT not in caplog.text


def test_the_accepted_request_is_logged_with_ids_and_no_text(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    posted = submit(client, "doc-1", TEXT)
    accepted = [record for record in caplog.records if record.getMessage() == "request accepted"]
    assert len(accepted) == 1
    fields = accepted[0].__dict__
    assert fields["run_id"] == posted["run_id"] and fields["action"] == "create"
    assert fields["document_id"] == "doc-1" and "request_id" in fields
    assert TEXT not in caplog.text


def test_a_request_the_database_refused_leaves_no_file_to_replay(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """The client saw the error and may send newer text; replaying this one later would undo it."""
    dead = "postgresql+psycopg://nobody:pw@127.0.0.1:1/none?connect_timeout=1"
    app = create_app(settings.model_copy(update={"database_url": dead}))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/process", json={"document_id": "doc-1", "text": "Old text."})
    assert response.status_code == 503
    assert list(settings.requests_dir.glob("*.json")) == []
