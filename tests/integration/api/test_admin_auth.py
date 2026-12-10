"""Admin authentication: every admin route is closed without the exact token."""

import pytest
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.integration.api.conftest import ADMIN_TOKEN, make_settings
from tests.support.api_extra import error_of, post_raw
from tests.support.classification import rows

PROMPT = {"name": "classify_v1", "kind": "classification", "template": "Classify carefully."}
ZIP = {"label": "ZIP", "pattern": [{"SHAPE": "ddddd"}], "confidence": "review"}
CASE = {
    "dataset": "default", "target_stage": "classification", "text": "Zurich Re insures it.",
    "expected": {"token": "Zurich Re", "nlp_entity_type": "GPE", "classification": "COMPANY"},
}  # fmt: skip
ROUTES: list[tuple[str, str, object]] = [
    ("GET", "/admin/config", None),
    ("POST", "/admin/prompts", PROMPT),
    ("POST", "/admin/entity-ruler-patterns", {"add": [ZIP]}),
    ("POST", "/admin/escalation-tiers", {"tiers": []}),
    ("POST", "/admin/golden-set", {"cases": [CASE]}),
    ("POST", "/admin/evaluations", {"kind": "ruleset", "version": "1", "activate": True}),
]
WRONG_HEADERS: list[dict[str, str] | dict[bytes, bytes]] = [
    {},
    {"X-Admin-Token": ""},
    {"X-Admin-Token": "wrong"},
    {"X-Admin-Token": ADMIN_TOKEN[:-1]},
    {"X-Admin-Token": ADMIN_TOKEN + "x"},
    {"X-Admin-Token": ADMIN_TOKEN.upper()},
    {"X-Admin-Token": f"{ADMIN_TOKEN} {ADMIN_TOKEN}"},
    {"X-Admin-Token": f"Bearer {ADMIN_TOKEN}"},
    {b"X-Admin-Token": "t\u00e9st-admin-token".encode()},
    {"X-Admin-Token": "x" * 10_000},
    {"Authorization": f"Bearer {ADMIN_TOKEN}"},
    {"X-Admin": ADMIN_TOKEN},
    {"Cookie": f"x-admin-token={ADMIN_TOKEN}"},
]
CONFIG_TABLES = ("prompts", "entity_ruler_patterns", "escalation_tiers", "golden_set")


def config_rows(uow: SqlUnitOfWork) -> list[object]:
    """How many rows each configuration table holds, and how many of them are active."""
    counts: list[object] = [rows(uow, f"select count(*) from {name}") for name in CONFIG_TABLES]
    for name in CONFIG_TABLES[:3]:
        counts.append(rows(uow, f"select count(*) from {name} where status = 'active'"))
    return counts


@pytest.mark.parametrize(("method", "path", "body"), ROUTES, ids=[r[1] for r in ROUTES])
def test_every_admin_route_refuses_anything_but_the_exact_token(
    client: TestClient, seeded: SqlUnitOfWork, method: str, path: str, body: object
) -> None:
    before = config_rows(seeded)
    replies = set()
    for headers in WRONG_HEADERS:
        response = client.request(method, path, json=body, headers=headers)
        assert response.status_code == 401, (headers, response.text)
        assert error_of(response)["code"] == "unauthorized"
        replies.add(response.text)
    assert len(replies) == 1, "the refusal must not depend on how the token was wrong"
    assert ADMIN_TOKEN not in replies.pop()
    assert config_rows(seeded) == before, "an unauthenticated call changed the configuration"


@pytest.mark.parametrize("path", [route[1] for route in ROUTES if route[0] == "POST"])
def test_the_token_is_checked_before_the_body_is_validated(client: TestClient, path: str) -> None:
    method = "POST"
    invalid = client.request(method, path, json={"unexpected": "shape"})
    assert invalid.status_code == 401
    with_token = client.request(
        method, path, json={"unexpected": "shape"}, headers={"X-Admin-Token": ADMIN_TOKEN}
    )
    assert with_token.status_code == 422


def test_the_token_is_not_accepted_in_the_query_string_or_the_body(client: TestClient) -> None:
    assert client.get(f"/admin/config?x_admin_token={ADMIN_TOKEN}").status_code == 401
    assert client.get(f"/admin/config?X-Admin-Token={ADMIN_TOKEN}").status_code == 401
    smuggled = client.post("/admin/prompts", json={**PROMPT, "x_admin_token": ADMIN_TOKEN})
    assert smuggled.status_code == 401


def test_the_header_name_is_case_insensitive_but_the_value_is_exact(client: TestClient) -> None:
    for name in ("X-Admin-Token", "x-admin-token", "X-ADMIN-TOKEN"):
        assert client.get("/admin/config", headers={name: ADMIN_TOKEN}).status_code == 200
    assert (
        client.get("/admin/config", headers={"X-Admin-Token": ADMIN_TOKEN + " x"}).status_code
        == 401
    )


@pytest.mark.parametrize("path", ["/admin", "/admin/", "/admin/nope", "/admin/config/secret",
                                  "/admin/prompts/1", "/admin/../admin/users"])  # fmt: skip
def test_unknown_admin_paths_tell_nothing_to_a_caller_without_the_token(
    client: TestClient, path: str
) -> None:
    """Without the token every /admin path answers 401, so routes cannot be enumerated;
    with it, a path that does not exist is an ordinary 404."""
    known = client.get("/admin/config")
    for headers in ({}, {"X-Admin-Token": "wrong"}):
        reply = client.get(path, headers=headers, follow_redirects=False)
        assert (reply.status_code, reply.text) == (401, known.text)
    admitted = client.get(path, headers={"X-Admin-Token": ADMIN_TOKEN}, follow_redirects=False)
    assert admitted.status_code == 404
    assert error_of(admitted) == {"code": "not_found", "message": "Not Found"}


def test_a_wrong_method_on_an_admin_route_is_405_and_changes_nothing(
    client: TestClient, seeded: SqlUnitOfWork
) -> None:
    before = config_rows(seeded)
    for method, path in (("GET", "/admin/prompts"), ("DELETE", "/admin/prompts"),
                         ("POST", "/admin/config"), ("PUT", "/admin/golden-set"),
                         ("DELETE", "/admin/config")):  # fmt: skip
        response = client.request(method, path, headers={"X-Admin-Token": ADMIN_TOKEN})
        assert response.status_code == 405, (method, path)
        assert error_of(response)["code"] == "method_not_allowed"
    assert config_rows(seeded) == before


def test_public_routes_ignore_the_admin_token_entirely(client: TestClient) -> None:
    for headers in ({}, {"X-Admin-Token": "wrong"}, {"X-Admin-Token": ADMIN_TOKEN}):
        assert client.get("/documents", headers=headers).status_code == 200
        assert client.get("/ops/metrics", headers=headers).status_code == 200
        assert client.get("/ui/", headers=headers).status_code == 200
        posted = client.post(
            "/process", json={"document_id": "doc-1", "text": "Some text."}, headers=headers
        )
        assert posted.status_code == 202


def test_a_disabled_admin_api_says_so_without_touching_the_configuration(
    seeded: SqlUnitOfWork, database_url: str
) -> None:
    app = create_app(make_settings(database_url, admin_api_token=None))
    before = config_rows(seeded)
    with TestClient(app, raise_server_exceptions=False) as closed:
        for method, path, body in ROUTES:
            response = closed.request(method, path, json=body, headers={"X-Admin-Token": ""})
            assert response.status_code == 503, (path, response.text)
            error = error_of(response)
            assert error["code"] == "service_unavailable" and "ADMIN_API_TOKEN" in error["message"]
        assert closed.get("/documents").status_code == 200, "the public API keeps working"
    assert config_rows(seeded) == before


def test_each_application_checks_its_own_token(seeded: SqlUnitOfWork, database_url: str) -> None:
    other = create_app(make_settings(database_url, admin_api_token="another-secret"))
    with TestClient(other) as client:
        assert (
            client.get("/admin/config", headers={"X-Admin-Token": ADMIN_TOKEN}).status_code == 401
        )
        mine = client.get("/admin/config", headers={"X-Admin-Token": "another-secret"})
        assert mine.status_code == 200


def test_the_configured_token_never_appears_in_any_response(client: TestClient) -> None:
    headers = {"X-Admin-Token": ADMIN_TOKEN}
    replies = [
        client.get("/admin/config", headers=headers),
        client.post("/admin/prompts", json=PROMPT, headers=headers),
        client.post("/admin/prompts", json={"bad": 1}, headers=headers),
        client.get("/openapi.json"),
        client.get("/ops/metrics"),
        client.get("/health"),
    ]
    for reply in replies:
        assert ADMIN_TOKEN not in reply.text
        assert ADMIN_TOKEN not in str(reply.headers)


def test_malformed_json_without_a_token_is_still_401(client: TestClient) -> None:
    assert post_raw(client, b'{"name": ', path="/admin/prompts").status_code == 401
