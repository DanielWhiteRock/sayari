"""POST /process."""

from fastapi.testclient import TestClient

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.integration.api.conftest import EXAMPLE, Process
from tests.support.classification import rows


def post(client: TestClient, **body: object):  # type: ignore[no-untyped-def]
    return client.post("/process", json={"document_id": "doc-1", "text": EXAMPLE, **body})


def test_process_returns_202_with_run(client: TestClient, seeded: SqlUnitOfWork) -> None:
    response = post(client)
    body = response.json()
    assert response.status_code == 202
    assert body["document_id"] == "doc-1" and body["run_number"] == 1
    assert body["status"] == "pending" and len(body["run_id"]) == 36
    assert set(body) == {"document_id", "run_id", "run_number", "status"}
    assert rows(seeded, "select stage, status from jobs") == [("extraction", "pending")]


def test_same_text_returns_the_same_run(client: TestClient) -> None:
    assert post(client).json()["run_id"] == post(client).json()["run_id"]


def test_changed_text_starts_run_two(client: TestClient) -> None:
    first = post(client).json()
    second = post(client, text="Entirely different text.").json()
    assert second["run_number"] == 2 and second["run_id"] != first["run_id"]


def test_force_reruns_the_same_text(client: TestClient) -> None:
    post(client)
    assert post(client, force=True).json()["run_number"] == 2


def test_posting_a_completed_document_again_changes_nothing(
    client: TestClient, completed_doc: str, seeded: SqlUnitOfWork
) -> None:
    before = rows(seeded, "select id, classified_at from tokens order by id")
    again = client.post("/process", json={"document_id": completed_doc, "text": _longer()})
    assert again.status_code == 202 and again.json()["status"] == "completed"
    assert rows(seeded, "select id, classified_at from tokens order by id") == before


def _longer() -> str:
    from tests.integration.api.conftest import LONGER

    return LONGER


def test_full_rerun_replaces_tokens(
    client: TestClient, completed_doc: str, process: Process, seeded: SqlUnitOfWork
) -> None:
    old_ids = {row[0] for row in rows(seeded, "select id from tokens")}
    process(completed_doc, "Peter Novak moved to Madrid in 2024.")
    new_ids = {row[0] for row in rows(seeded, "select id from tokens")}
    assert new_ids and new_ids.isdisjoint(old_ids)
    status = client.get(f"/documents/{completed_doc}/status").json()
    assert status["run_number"] == 2 and status["status"] == "completed"
    assert status["total_tokens"] == len(new_ids)


def test_unicode_text_round_trips(client: TestClient, seeded: SqlUnitOfWork) -> None:
    text = "Zoë Müller — São Paulo 🎉\n\ttabs and\fpage breaks"
    assert post(client, text=text).status_code == 202
    assert rows(seeded, "select source_text, size_bytes from runs") == [(text, len(text.encode()))]


def test_empty_text_is_accepted(client: TestClient) -> None:
    assert post(client, text="").status_code == 202
