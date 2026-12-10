"""What the API decides before it ever needs the database: routing, validation, auth, the UI."""

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app, create_app_from_env
from docpipe.infrastructure.settings import Settings

DEAD_URL = "postgresql+psycopg://nobody:secret-pw@127.0.0.1:1/none?connect_timeout=1"
TOKEN = "unit-admin-token"
ADMIN = {"X-Admin-Token": TOKEN}


def settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "database_url": DEAD_URL, "llm_provider": "stub", "admin_api_token": TOKEN,
        "requests_dir": Path(tempfile.mkdtemp(prefix="requests-")),
    }  # fmt: skip
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(settings()), raise_server_exceptions=False) as test_client:
        yield test_client


def test_the_schema_lists_the_documented_routes_and_hides_the_ui(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    routes = {(method.upper(), path) for path, item in paths.items() for method in item}
    assert routes == {
        ("POST", "/process"),
        ("GET", "/documents"),
        ("GET", "/documents/{document_id}/status"),
        ("GET", "/documents/{document_id}/text"),
        ("GET", "/documents/{document_id}/tokens"),
        ("GET", "/tokens"),
        ("GET", "/tokens/{token_id}/trace"),
        ("GET", "/health"),
        ("GET", "/ops/metrics"),
        ("GET", "/admin/config"),
        ("DELETE", "/admin/request-files"),
        ("POST", "/admin/prompts"),
        ("POST", "/admin/entity-ruler-patterns"),
        ("POST", "/admin/escalation-tiers"),
        ("POST", "/admin/golden-set"),
        ("POST", "/admin/evaluations"),
    }


def test_the_schema_documents_the_token_filters_and_their_limits(client: TestClient) -> None:
    operation = client.get("/openapi.json").json()["paths"]["/documents/{document_id}/tokens"]
    parameters = {item["name"]: item for item in operation["get"]["parameters"]}
    assert {"classification", "page", "status", "nlp_confidence", "nlp_entity_type", "limit",
            "offset", "document_id"} == set(parameters)  # fmt: skip
    limit = parameters["limit"]["schema"]
    assert (limit["minimum"], limit["maximum"], limit["default"]) == (1, 500, 50)
    assert parameters["document_id"]["required"] is True


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/process", {"document_id": "bad id", "text": "t"}),
        ("POST", "/process", {"document_id": "doc-1"}),
        ("GET", "/documents?limit=0", None),
        ("GET", "/documents/bad%20id/status", None),
        ("GET", "/documents/bad%20id/text", None),
        ("GET", "/documents/doc-1/tokens?classification=ROBOT", None),
        ("GET", "/tokens?limit=501", None),
        ("GET", "/tokens/not-a-uuid/trace", None),
    ],
)
def test_invalid_requests_are_refused_without_asking_the_database(
    client: TestClient, method: str, path: str, body: object
) -> None:
    response = client.request(method, path, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize(
    ("method", "path", "status", "code"),
    [
        ("GET", "/nope", 404, "not_found"),
        ("GET", "/process", 405, "method_not_allowed"),
        ("DELETE", "/documents", 405, "method_not_allowed"),
        ("POST", "/ops/metrics", 405, "method_not_allowed"),
        ("GET", "/ui/missing.js", 404, "not_found"),
    ],
)
def test_routing_errors_do_not_depend_on_the_database(
    client: TestClient, method: str, path: str, status: int, code: str
) -> None:
    response = client.request(method, path)
    assert response.status_code == status and response.json()["error"]["code"] == code


def test_admin_authentication_comes_before_any_database_access(client: TestClient) -> None:
    assert client.get("/admin/config").status_code == 401
    assert client.get("/admin/config", headers={"X-Admin-Token": "wrong"}).status_code == 401
    through = client.get("/admin/config", headers=ADMIN)
    assert through.status_code == 503 and through.json()["error"]["code"] == "service_unavailable"
    assert through.headers["retry-after"] == "5"


@pytest.mark.parametrize("token", [None, ""])
def test_without_a_configured_token_the_admin_api_is_off_for_everyone(token: str | None) -> None:
    app = create_app(settings(admin_api_token=token))
    with TestClient(app, raise_server_exceptions=False) as client:
        for headers in ({}, {"X-Admin-Token": ""}, ADMIN):
            response = client.get("/admin/config", headers=headers)
            assert response.status_code == 503
            assert "Retry-After" not in response.headers, "waiting will not enable it"
            assert "ADMIN_API_TOKEN" in response.json()["error"]["message"]


def test_the_body_limit_comes_from_the_settings() -> None:
    app = create_app(settings(max_body_bytes=64))
    with TestClient(app, raise_server_exceptions=False) as client:
        large = client.post("/process", json={"document_id": "d", "text": "x" * 64})
        assert large.status_code == 413
        assert large.json()["error"]["message"] == "The request body is larger than 64 bytes."
        small = client.post("/process", json={"document_id": "bad id", "text": "x"})
        assert small.status_code == 422, "a small body is read and validated"
        oversized_admin = client.post("/admin/prompts", content=b"x" * 65)
        assert oversized_admin.status_code == 413, "the limit covers every route"


def test_building_the_application_does_not_connect_to_the_database() -> None:
    app = create_app(settings(database_url="postgresql+psycopg://u:p@host.invalid:5432/db"))
    with TestClient(app) as client:
        assert client.get("/ui/").status_code == 200
        assert client.get("/openapi.json").status_code == 200


@pytest.fixture
def default_logging() -> Iterator[None]:
    try:
        yield
    finally:
        structlog.reset_defaults()


def test_the_environment_factory_reads_the_database_and_admin_token_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, default_logging: None
) -> None:
    monkeypatch.setenv("DATABASE_URL", DEAD_URL)
    monkeypatch.setenv("ADMIN_API_TOKEN", "token-from-env")
    monkeypatch.setenv("MAX_BODY_BYTES", "128")
    with TestClient(create_app_from_env(), raise_server_exceptions=False) as client:
        assert client.get("/admin/config", headers=ADMIN).status_code == 401
        accepted = client.get("/admin/config", headers={"X-Admin-Token": "token-from-env"})
        assert accepted.status_code == 503, "authenticated, then stopped by the dead database"
        assert client.post("/process", content=b"x" * 129).status_code == 413
    structlog.reset_defaults()
