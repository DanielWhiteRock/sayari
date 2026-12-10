"""On startup the API replays every request file that never reached the database."""

import logging
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.request_files import RequestFileStore
from docpipe.infrastructure.settings import Settings
from tests.support.api_extra import submit
from tests.support.classification import rows

TEXT = "Maria Lopez joined Northwind Holdings in Berlin."
DEAD_URL = "postgresql+psycopg://nobody:pw@127.0.0.1:1/none?connect_timeout=1"


def start(settings: Settings) -> None:
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        assert client.get("/documents").status_code in (200, 503)


def stored_requests(uow: SqlUnitOfWork) -> list[tuple[object, ...]]:
    return rows(uow, "select id, document_id, source, file_name from requests order by received_at")


def criticals(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.CRITICAL]


def test_a_file_that_never_reached_the_database_is_submitted_on_startup(
    seeded: SqlUnitOfWork, settings: Settings
) -> None:
    request_id = uuid4()
    name = RequestFileStore(settings.requests_dir).write(
        request_id, {"document_id": "doc-9", "text": TEXT, "force": False}
    )
    start(settings)
    assert stored_requests(seeded) == [(request_id, "doc-9", "replay", name)]
    assert rows(seeded, "select status from runs where document_id = 'doc-9'") == [("pending",)]


def test_a_file_already_recorded_is_left_alone(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    submit(client, "doc-1", TEXT)
    start(settings)
    start(settings)
    assert [row[2] for row in stored_requests(seeded)] == ["api"]
    assert rows(seeded, "select count(*) from runs") == [(1,)]


def test_replaying_twice_gives_one_request_and_one_run(
    seeded: SqlUnitOfWork, settings: Settings
) -> None:
    RequestFileStore(settings.requests_dir).write(uuid4(), {"document_id": "doc-9", "text": TEXT})
    start(settings)
    start(settings)
    assert len(stored_requests(seeded)) == 1
    assert rows(seeded, "select count(*) from runs") == [(1,)]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        (f"{uuid4()}.json", b'{"document_id": "doc-9", "text": '),
        (f"{uuid4()}.json", b'{"document_id": "doc 9!", "text": "x"}'),
        (f"{uuid4()}.json", b'{"document_id": "doc-9", "text": "   "}'),
        ("not-a-uuid.json", b'{"document_id": "doc-9", "text": "x"}'),
    ],
    ids=["truncated", "bad-id", "blank-text", "bad-name"],
)
def test_a_file_that_cannot_be_replayed_is_moved_aside_and_logged_as_critical(
    seeded: SqlUnitOfWork,
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    name: str,
    content: bytes,
) -> None:
    settings.requests_dir.mkdir(parents=True, exist_ok=True)
    (settings.requests_dir / name).write_bytes(content)
    caplog.set_level(logging.INFO)
    start(settings)
    assert (settings.requests_dir / "rejected" / name).exists()
    assert not (settings.requests_dir / name).exists()
    assert criticals(caplog) == ["request replay rejected"]
    assert stored_requests(seeded) == []


def test_with_the_database_down_the_api_still_starts_and_the_file_waits(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    name = RequestFileStore(settings.requests_dir).write(
        uuid4(), {"document_id": "doc-9", "text": TEXT}
    )
    caplog.set_level(logging.INFO)
    start(settings.model_copy(update={"database_url": DEAD_URL}))
    assert criticals(caplog) == ["request replay failed"]
    assert (settings.requests_dir / name).exists()
    assert TEXT not in caplog.text


def test_replayed_requests_are_logged_with_ids(
    seeded: SqlUnitOfWork, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    request_id = uuid4()
    RequestFileStore(settings.requests_dir).write(
        request_id, {"document_id": "doc-9", "text": TEXT}
    )
    caplog.set_level(logging.INFO)
    start(settings)
    replayed = [r for r in caplog.records if r.getMessage() == "request replayed"]
    assert len(replayed) == 1 and replayed[0].__dict__["request_id"] == str(request_id)
    finished = [r for r in caplog.records if r.getMessage() == "request replay finished"]
    assert finished[0].__dict__["replayed"] == 1 and finished[0].__dict__["rejected"] == 0
    assert TEXT not in caplog.text
    assert UUID(str(replayed[0].__dict__["run_id"]))


def test_an_empty_or_missing_folder_replays_nothing(settings: Settings, tmp_path: Path) -> None:
    start(settings.model_copy(update={"requests_dir": tmp_path / "never-created"}))
    assert not (tmp_path / "never-created").exists()
