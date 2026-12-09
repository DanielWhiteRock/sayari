"""GET /documents/{id}/status and GET /health."""

from fastapi.testclient import TestClient

from tests.integration.api.conftest import EXAMPLE


def test_status_right_after_posting(client: TestClient) -> None:
    client.post("/process", json={"document_id": "doc-1", "text": EXAMPLE})
    body = client.get("/documents/doc-1/status").json()
    assert body["status"] == "pending" and body["run_number"] == 1
    assert body["size_bytes"] == len(EXAMPLE)
    assert (body["processed_count"], body["total_tokens"], body["failed_count"]) == (0, None, 0)
    assert body["extraction"] == {
        "status": "pending", "attempts": 0, "started_at": None, "ended_at": None,
        "duration_seconds": None, "last_error": None,
    }  # fmt: skip
    assert body["classification"] is None


def test_status_shows_progress_and_both_durations(client: TestClient, completed_doc: str) -> None:
    body = client.get(f"/documents/{completed_doc}/status").json()
    assert body["status"] == "completed"
    assert body["processed_count"] == body["total_tokens"] > 5
    for stage in ("extraction", "classification"):
        assert body[stage]["status"] == "succeeded" and body[stage]["attempts"] == 1
        assert body[stage]["started_at"] <= body[stage]["ended_at"]
        assert body[stage]["duration_seconds"] >= 0
    assert set(body) == {
        "document_id", "run_id", "run_number", "status", "size_bytes", "processed_count",
        "total_tokens", "failed_count", "extraction", "classification",
    }  # fmt: skip


def test_status_of_failed_run_shows_last_error(client: TestClient, auth_failed_doc: str) -> None:
    body = client.get(f"/documents/{auth_failed_doc}/status").json()
    assert body["status"] == "failed"
    assert body["classification"]["status"] == "failed"
    assert body["classification"]["last_error"] == (
        "LLM authentication failed: check ANTHROPIC_API_KEY"
    )
    assert body["extraction"]["status"] == "succeeded"
    assert body["processed_count"] < body["total_tokens"]


def test_status_never_returns_the_document_text(client: TestClient, completed_doc: str) -> None:
    assert "John Smith" not in client.get(f"/documents/{completed_doc}/status").text


def test_health_reports_the_database(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}
