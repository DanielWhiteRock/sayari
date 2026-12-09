"""Every error has one shape and never echoes document text."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.integration.api.conftest import make_settings

DEAD_URL = "postgresql+psycopg://nobody:secret-pw@127.0.0.1:1/none?connect_timeout=1"


@pytest.fixture
def client_small_limit(seeded: SqlUnitOfWork, database_url: str) -> Iterator[TestClient]:
    app = create_app(make_settings(database_url, max_body_bytes=200))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def client_broken_db() -> Iterator[TestClient]:
    with TestClient(create_app(make_settings(DEAD_URL)), raise_server_exceptions=False) as broken:
        yield broken


def error_of(response) -> dict[str, str]:  # type: ignore[no-untyped-def]
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}
    return body["error"]  # type: ignore[no-any-return]


def test_body_over_limit_is_413(client_small_limit: TestClient) -> None:
    big = client_small_limit.post("/process", json={"document_id": "d", "text": "x" * 500})
    assert big.status_code == 413 and error_of(big)["code"] == "payload_too_large"
    small = client_small_limit.post("/process", json={"document_id": "d", "text": "ok"})
    assert small.status_code == 202


def test_body_over_limit_without_a_content_length_is_413(client_small_limit: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        yield b'{"document_id": "d", "text": "'
        yield b"x" * 500
        yield b'"}'

    response = client_small_limit.post(
        "/process", content=chunks(), headers={"content-type": "application/json"}
    )
    assert response.status_code == 413 and error_of(response)["code"] == "payload_too_large"


@pytest.mark.parametrize(
    "body",
    [
        {"text": "no id"},
        {"document_id": "doc-1"},
        {"document_id": "has space", "text": "t"},
        {"document_id": "../etc/passwd", "text": "t"},
        {"document_id": "", "text": "t"},
        {"document_id": "x" * 129, "text": "t"},
        {"document_id": "doc-1", "text": 42},
        {"document_id": "doc-1", "text": "nul \u0000 byte"},
        {"document_id": "doc-1", "text": "t", "force": "maybe"},
        {"document_id": "doc-1", "text": "t", "extra": 1},
    ],
)
def test_bad_document_id_and_missing_text_are_422(
    client: TestClient, body: dict[str, object]
) -> None:
    response = client.post("/process", json=body)
    assert response.status_code == 422 and error_of(response)["code"] == "validation_error"


def test_validation_error_does_not_echo_the_document_text(client: TestClient) -> None:
    secret = "Confidential merger with Acme Corp"
    response = client.post("/process", json={"document_id": "bad id", "text": secret})
    assert response.status_code == 422 and secret not in response.text
    assert "document_id" in error_of(response)["message"]


def test_malformed_json_is_422(client: TestClient) -> None:
    response = client.post(
        "/process", content=b'{"document_id": ', headers={"content-type": "application/json"}
    )
    assert response.status_code == 422 and error_of(response)["code"] == "validation_error"


@pytest.mark.parametrize(
    "path",
    [
        "/documents/nope/status",
        "/documents/nope/tokens",
        f"/tokens/{uuid4()}/trace",
        "/no/such/route",
    ],
)
def test_unknown_document_is_404(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404 and error_of(response)["code"] == "not_found"


@pytest.mark.parametrize(
    "query",
    [
        "classification=ROBOT", "status=done", "nlp_confidence=medium", "page=0",
        "limit=0", "limit=501", "offset=-1", "page=two",
    ],
)  # fmt: skip
def test_invalid_classification_filter_is_422_not_empty_list(
    client: TestClient, completed_doc: str, query: str
) -> None:
    for path in (f"/documents/{completed_doc}/tokens", "/tokens"):
        response = client.get(f"{path}?{query}")
        assert response.status_code == 422 and error_of(response)["code"] == "validation_error"


def test_trace_with_a_malformed_token_id_is_422(client: TestClient) -> None:
    assert client.get("/tokens/not-a-uuid/trace").status_code == 422


def test_wrong_method_is_405_in_the_error_shape(client: TestClient) -> None:
    response = client.get("/process")
    assert response.status_code == 405 and error_of(response)["code"] == "method_not_allowed"


@pytest.mark.parametrize("path", ["/documents/doc-1/status", "/tokens", "/health"])
def test_database_down_is_503_with_retry_after(client_broken_db: TestClient, path: str) -> None:
    response = client_broken_db.get(path)
    assert response.status_code == 503 and response.headers["retry-after"] == "5"
    assert error_of(response)["code"] == "service_unavailable"
    assert "secret-pw" not in response.text


def test_post_with_database_down_is_503(client_broken_db: TestClient) -> None:
    response = client_broken_db.post("/process", json={"document_id": "d", "text": "t"})
    assert response.status_code == 503 and "secret-pw" not in response.text
