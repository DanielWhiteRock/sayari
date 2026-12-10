"""Hostile input: it is stored and returned as data, or refused, and never breaks the service."""

import pytest
from fastapi.testclient import TestClient

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.integration.api.conftest import Process
from tests.support.api_extra import assert_no_internals, error_of, get_json, submit
from tests.support.classification import rows

SCRIPT = "<script>alert(document.cookie)</script>"
HTML = (
    f"{SCRIPT}<img src=x onerror=alert(1)> John Smith works at Acme Corp.\n"
    '</textarea><svg onload=alert(2)> "quoted" & &amp; Maria Lopez lives in Berlin.'
)
SQL = "Robert'); DROP TABLE runs;-- met John Smith at Acme Corp on 2025-01-31. \\ %s {0} $1 :d"
TRICKY = [
    "\u202egnp.exe John Smith\u202c signed for Acme Corp.",
    "Z\u0361a\u0489l\u0337g\u034fo text with John Smith and \u0645\u0631\u062d\u0628\u0627.",
    "\ufeffBOM first, then John Smith.\u2028Line separator\u2029and paragraph separator.",
    "Control \x01\x02\x07\x1b[31m characters \x7f around John Smith.",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467 family, flags \U0001f1e9\U0001f1ea, John Smith.",
    "{{7*7}} ${jndi:ldap://x/a} %00 ../../etc/passwd John Smith",
]
HOSTILE_PATH_IDS = [
    "%3Cscript%3Ealert(1)%3C%2Fscript%3E",
    "..%2F..%2Fetc%2Fpasswd",
    "..%5C..%5Cwindows",
    "doc-1%00",
    "%00",
    "doc%0Aid",
    "doc%20id",
    "d%C3%A9j%C3%A0",
    "%F0%9F%8E%89",
    "%ff%fe",
    "'%20or%20'1'%3D'1",
    "a" * 129,
    "a" * 20_000,
]


def test_markup_in_a_document_is_processed_as_plain_text(
    client: TestClient, process: Process
) -> None:
    process("doc-1", HTML)
    assert get_json(client, "/documents/doc-1/status")["status"] == "completed"
    text = client.get("/documents/doc-1/text")
    assert text.headers["content-type"] == "application/json" and text.json()["text"] == HTML
    tokens = get_json(client, "/documents/doc-1/tokens", limit=500)["items"]
    assert {"John Smith", "Maria Lopez"} <= {item["text"] for item in tokens}
    assert all(HTML[item["char_start"] : item["char_end"]] == item["text"] for item in tokens)


def test_every_endpoint_that_can_carry_document_text_answers_as_json(
    client: TestClient, process: Process
) -> None:
    process("doc-1", HTML)
    token_id = get_json(client, "/documents/doc-1/tokens", nlp_confidence="low")["items"][0]["id"]
    paths = ["/documents/doc-1/text", "/documents/doc-1/tokens", "/tokens",
             f"/tokens/{token_id}/trace", "/documents", "/documents/doc-1/status"]  # fmt: skip
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"] == "application/json", path
    for path in ("/documents", "/documents/doc-1/status", "/ops/metrics"):
        assert "alert(" not in client.get(path).text, f"{path} must not carry document text"


def test_sql_shaped_text_is_stored_verbatim_and_harms_nothing(
    client: TestClient, process: Process, seeded: SqlUnitOfWork
) -> None:
    submit(client, "other", "An unrelated document.")
    process("doc-1", SQL)
    assert get_json(client, "/documents/doc-1/text")["text"] == SQL
    assert rows(seeded, "select count(*) from runs") == [(2,)]
    assert get_json(client, "/documents")["total"] == 2
    assert "John Smith" in {
        item["text"] for item in get_json(client, "/documents/doc-1/tokens")["items"]
    }


@pytest.mark.parametrize("text", TRICKY, ids=range(len(TRICKY)))
def test_unusual_unicode_and_control_characters_round_trip_and_complete(
    client: TestClient, process: Process, text: str
) -> None:
    process("doc-1", text)
    status = get_json(client, "/documents/doc-1/status")
    assert status["status"] == "completed" and status["size_bytes"] == len(text.encode())
    assert get_json(client, "/documents/doc-1/text")["text"] == text
    for item in get_json(client, "/documents/doc-1/tokens", limit=500)["items"]:
        assert text[item["char_start"] : item["char_end"]] == item["text"]


def test_text_with_no_spaces_or_sentences_is_processed(
    client: TestClient, process: Process
) -> None:
    wall = "A" * 30_000 + "\n" + "9" * 30_000 + "\n" + "John Smith" * 2_000
    process("doc-1", wall)
    status = get_json(client, "/documents/doc-1/status")
    assert status["status"] == "completed" and status["size_bytes"] == len(wall)
    assert status["processed_count"] == status["total_tokens"]


@pytest.mark.parametrize("suffix", ["status", "text", "tokens"])
@pytest.mark.parametrize("document_id", HOSTILE_PATH_IDS, ids=range(len(HOSTILE_PATH_IDS)))
def test_a_hostile_document_id_in_the_path_is_refused_without_being_echoed(
    client: TestClient, completed_doc: str, document_id: str, suffix: str
) -> None:
    response = client.get(f"/documents/{document_id}/{suffix}")
    assert response.status_code in (404, 422), response.text
    error = error_of(response)
    assert error["code"] in ("not_found", "validation_error")
    assert_no_internals(response)
    for fragment in ("<script", "passwd", "windows", "aaaaaaaaaa", "' or '"):
        assert fragment not in response.text


@pytest.mark.parametrize(
    "path",
    [
        "/<script>alert(1)</script>",
        "/documents/doc-1/status/<img src=x>",
        "/process/%2e%2e/admin/config",
        "/%2e%2e/%2e%2e/etc/passwd",
        "/documents/doc-1/tokens/" + "x" * 10_000,
        "/tokens/%00/trace/extra",
        "/.env",
        "/static/app.js",
    ],
)
def test_an_unknown_path_is_a_plain_404_that_does_not_repeat_the_path(
    client: TestClient, path: str
) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert error_of(response) == {"code": "not_found", "message": "Not Found"}


def test_a_hostile_query_string_never_reaches_a_response_or_breaks_paging(
    client: TestClient, completed_doc: str
) -> None:
    baseline = get_json(client, "/documents/doc-1/tokens")
    noisy = client.get(
        "/documents/doc-1/tokens",
        params={"<script>": SCRIPT, "sort": "id; drop table tokens", "limit[]": "9", "q": "\x00"},
    )
    assert noisy.status_code == 200 and noisy.json() == baseline
    refused = client.get("/documents/doc-1/tokens", params={"limit": SCRIPT, "status": SCRIPT})
    assert refused.status_code == 422 and "alert(" not in refused.text
    assert "query.limit" in error_of(refused)["message"]


def test_the_service_keeps_answering_after_a_burst_of_bad_requests(
    client: TestClient, completed_doc: str
) -> None:
    before = get_json(client, "/documents/doc-1/tokens", limit=500)
    attempts = [
        client.post(
            "/process", content=b"\x00\x01\x02", headers={"content-type": "application/json"}
        ),
        client.post("/process", json={"document_id": "doc-1", "text": "x\x00"}),
        client.post("/process", json={"document_id": "../doc-1", "text": "x"}),
        client.get("/documents/doc-1%00/tokens"),
        client.get("/tokens/zzz/trace"),
        client.get("/tokens?limit=99999"),
        client.put("/documents/doc-1/text", json={"text": "overwrite"}),
        client.delete("/documents/doc-1"),
        client.get("/ui/../../../etc/passwd"),
    ]
    assert all(400 <= attempt.status_code < 500 for attempt in attempts)
    for attempt in attempts:
        error_of(attempt)
        assert_no_internals(attempt)
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}
    assert get_json(client, "/documents/doc-1/tokens", limit=500) == before
    assert get_json(client, "/documents/doc-1/status")["status"] == "completed"


def test_the_longest_allowed_document_id_works_on_every_route(
    client: TestClient, process: Process
) -> None:
    long_id = "L" * 128
    process(long_id, "John Smith works at Acme Corp.")
    assert get_json(client, f"/documents/{long_id}/status")["document_id"] == long_id
    assert get_json(client, f"/documents/{long_id}/text")["document_id"] == long_id
    assert get_json(client, f"/documents/{long_id}/tokens")["total"] > 0
    assert get_json(client, "/tokens")["items"][0]["document_id"] == long_id
    assert get_json(client, "/documents")["items"][0]["document_id"] == long_id


def test_dot_only_ids_are_valid_documents_reachable_when_percent_encoded(
    client: TestClient,
) -> None:
    for document_id, encoded in ((".", "%2e"), ("..", "%2e%2e"), ("...", "...")):
        submit(client, document_id, f"Text of {len(document_id)} dots.")
        status = client.get(f"/documents/{encoded}/status")
        assert status.status_code == 200 and status.json()["document_id"] == document_id
    assert get_json(client, "/documents")["total"] == 3
