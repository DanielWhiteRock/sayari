"""POST /process rejects every malformed request with a 422 and writes nothing."""

import json

import pytest
from fastapi.testclient import TestClient

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.api_extra import assert_no_internals, error_of, post_raw, submit
from tests.support.classification import rows

VALID = {"document_id": "doc-1", "text": "John Smith works at Acme Corp."}


def stored_documents(uow: SqlUnitOfWork) -> int:
    return int(str(rows(uow, "select count(*) from documents")[0][0]))


@pytest.mark.parametrize(
    ("raw", "names"),
    [
        (b"[1, 2]", "body"),
        (b'"just a string"', "body"),
        (b"null", "body"),
        (b"42", "body"),
        (b"", "body"),
        (b"{}", "body.document_id"),
        (b'{"document_id": "doc-1"', "body"),
    ],
    ids=["array", "string", "null", "number", "empty", "empty-object", "truncated"],
)
def test_a_body_that_is_not_a_complete_object_is_422(
    client: TestClient, seeded: SqlUnitOfWork, raw: bytes, names: str
) -> None:
    response = post_raw(client, raw)
    assert response.status_code == 422, response.text
    error = error_of(response)
    assert error["code"] == "validation_error" and names in error["message"]
    assert stored_documents(seeded) == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_id", 5),
        ("document_id", None),
        ("document_id", ["doc-1"]),
        ("document_id", {"id": "doc-1"}),
        ("document_id", True),
        ("text", None),
        ("text", 3.5),
        ("text", ["a", "b"]),
        ("text", {"body": "t"}),
        ("text", False),
        ("force", 1),
        ("force", 0),
        ("force", "true"),
        ("force", "false"),
        ("force", None),
        ("force", []),
    ],
)
def test_a_field_of_the_wrong_type_is_422_and_is_not_coerced(
    client: TestClient, seeded: SqlUnitOfWork, field: str, value: object
) -> None:
    response = client.post("/process", json={**VALID, field: value})
    assert response.status_code == 422, response.text
    assert f"body.{field}" in error_of(response)["message"]
    assert stored_documents(seeded) == 0


@pytest.mark.parametrize(
    "document_id",
    [
        "a",
        "x" * 128,
        "Report_2025.final-v2",
        "0",
        "-",
        "UPPER.lower_09",
    ],
)
def test_a_document_id_of_letters_digits_dot_dash_underscore_is_accepted(
    client: TestClient, document_id: str
) -> None:
    posted = submit(client, document_id, "Some text.")
    assert posted["document_id"] == document_id
    assert client.get(f"/documents/{document_id}/status").json()["run_id"] == posted["run_id"]


@pytest.mark.parametrize(
    "document_id",
    [
        "",
        "x" * 129,
        "x" * 100_000,
        "has space",
        " leading",
        "trailing ",
        "trailing-newline\n",
        "\ndoc",
        "tab\tid",
        "a/b",
        "a\\b",
        "../../etc/passwd",
        "doc?x=1",
        "doc#frag",
        "doc%20id",
        "d\u00e9j\u00e0",
        "\u6587\u66f8",
        "doc\u200b1",
        "doc\x00",
        "<script>alert(1)</script>",
        "'; drop table runs; --",
        "a,b",
        "a:b",
        "a+b",
        "a@b",
    ],
)
def test_a_document_id_outside_the_allowed_alphabet_is_422(
    client: TestClient, seeded: SqlUnitOfWork, document_id: str
) -> None:
    response = client.post("/process", json={"document_id": document_id, "text": "t"})
    assert response.status_code == 422, response.text
    assert "body.document_id" in error_of(response)["message"]
    assert stored_documents(seeded) == 0


def test_unknown_fields_are_rejected_and_named(client: TestClient, seeded: SqlUnitOfWork) -> None:
    response = client.post("/process", json={**VALID, "priority": "high", "callback_url": "x"})
    assert response.status_code == 422
    message = error_of(response)["message"]
    assert "body.priority" in message and "body.callback_url" in message
    assert stored_documents(seeded) == 0


def test_every_problem_in_a_request_is_reported_at_once(client: TestClient) -> None:
    response = client.post("/process", json={"document_id": "bad id", "text": 7, "force": "no"})
    message = error_of(response)["message"]
    assert response.status_code == 422
    for field in ("body.document_id", "body.text", "body.force"):
        assert field in message


@pytest.mark.parametrize(
    "body",
    [
        {"document_id": "SECRET-ID-VALUE with space", "text": "t"},
        {"document_id": "doc-1", "text": "t", "force": "SECRET-FORCE-VALUE"},
        {"document_id": "doc-1", "text": ["SECRET-TEXT-VALUE"]},
        {"document_id": "doc-1", "text": "SECRET-TEXT-VALUE \x00"},
        {"document_id": "doc-1", "text": "t", "SECRET-FIELD-NAME": "SECRET-EXTRA-VALUE"},
    ],
)
def test_a_validation_error_says_where_and_why_but_never_repeats_a_value(
    client: TestClient, body: dict[str, object]
) -> None:
    response = client.post("/process", json=body)
    assert response.status_code == 422
    assert_no_internals(response)
    for value in ("SECRET-ID-VALUE", "SECRET-FORCE-VALUE", "SECRET-TEXT-VALUE", "-EXTRA-VALUE"):
        assert value not in response.text


def test_a_nul_character_in_the_text_is_rejected_with_a_reason(client: TestClient) -> None:
    response = client.post("/process", json={"document_id": "doc-1", "text": "before\x00after"})
    assert response.status_code == 422
    message = error_of(response)["message"]
    assert "body.text" in message and "NUL" in message


@pytest.mark.parametrize(
    "headers",
    [{"content-type": "text/plain"}, {"content-type": "application/x-www-form-urlencoded"}, {}],
    ids=["text-plain", "form", "no-content-type"],
)
def test_json_sent_without_a_json_content_type_is_not_processed(
    client: TestClient, seeded: SqlUnitOfWork, headers: dict[str, str]
) -> None:
    response = client.post("/process", content=json.dumps(VALID).encode(), headers=headers)
    assert response.status_code == 415 and error_of(response)["code"] == "unsupported_media_type"
    assert stored_documents(seeded) == 0


@pytest.mark.parametrize(
    "raw",
    [b'{"document_id": "doc-1", "text": "\xff\xfe"}', b"[" * 100_000],
    ids=["invalid-utf8", "deeply-nested"],
)
def test_a_body_the_parser_cannot_read_is_a_client_error_in_the_envelope(
    client: TestClient, seeded: SqlUnitOfWork, raw: bytes
) -> None:
    response = post_raw(client, raw)
    assert response.status_code == 400, response.text
    error_of(response)
    assert_no_internals(response)
    assert stored_documents(seeded) == 0
    assert client.get("/health").status_code == 200


def test_non_finite_numbers_in_place_of_text_are_422(client: TestClient) -> None:
    for literal in (b"NaN", b"Infinity", b"-Infinity"):
        response = post_raw(client, b'{"document_id": "doc-1", "text": ' + literal + b"}")
        assert response.status_code == 422 and "body.text" in error_of(response)["message"]


def test_when_a_key_is_repeated_the_last_value_is_the_one_validated(client: TestClient) -> None:
    rejected = post_raw(client, b'{"document_id": "ok", "document_id": "not ok", "text": "t"}')
    assert rejected.status_code == 422
    accepted = post_raw(client, b'{"document_id": "not ok", "document_id": "ok", "text": "t"}')
    assert accepted.status_code == 202 and accepted.json()["document_id"] == "ok"


def test_force_defaults_to_false_and_explicit_false_means_the_same(client: TestClient) -> None:
    first = submit(client, "doc-1", "Same text.")
    assert submit(client, "doc-1", "Same text.", force=False)["run_id"] == first["run_id"]
    assert submit(client, "doc-1", "Same text.")["run_number"] == 1


def test_a_rejected_request_does_not_disturb_an_existing_document(
    client: TestClient, seeded: SqlUnitOfWork
) -> None:
    first = submit(client, "doc-1", "Original text.")
    for body in (
        {"document_id": "doc-1"},
        {"document_id": "doc-1", "text": "new\x00text"},
        {"document_id": "doc-1", "text": "new text", "force": "yes"},
        {"document_id": "doc-1", "text": "new text", "extra": True},
    ):
        assert client.post("/process", json=body).status_code == 422
    assert client.get("/documents/doc-1/text").json()["text"] == "Original text."
    assert rows(seeded, "select id::text, status from runs") == [(first["run_id"], "pending")]


def test_text_with_an_unpaired_surrogate_is_rejected_as_invalid(client: TestClient) -> None:
    response = post_raw(client, b'{"document_id": "doc-1", "text": "broken \\ud800 pair"}')
    assert response.status_code == 422, response.text
    assert "body.text" in error_of(response)["message"]


@pytest.mark.parametrize("text", ["", "   ", " \n\t "], ids=["empty", "spaces", "whitespace"])
def test_empty_or_blank_text_is_rejected(
    client: TestClient, seeded: SqlUnitOfWork, text: str
) -> None:
    response = client.post("/process", json={"document_id": "doc-1", "text": text})
    assert response.status_code == 422, response.text
    error = error_of(response)
    assert error["code"] == "validation_error" and "body.text" in error["message"]
    assert stored_documents(seeded) == 0


def test_a_body_that_is_not_json_is_unsupported(client: TestClient, seeded: SqlUnitOfWork) -> None:
    response = client.post(
        "/process", content=json.dumps(VALID), headers={"content-type": "text/plain"}
    )
    assert response.status_code == 415, response.text
    assert error_of(response)["code"] == "unsupported_media_type"
    assert stored_documents(seeded) == 0
