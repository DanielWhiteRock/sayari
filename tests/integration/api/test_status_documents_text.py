"""Status, the document list and the document text agree with each other at every stage."""

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import EXAMPLE, LONGER, Process
from tests.support.api_extra import (
    error_of,
    get_json,
    run_classification,
    run_extraction,
    submit,
)

UNICODE = (
    "Zo\u00eb M\u00fcller met Maria Lopez in S\u00e3o Paulo \U0001f389 on 2025-01-31.\f"
    "\u05e9\u05dc\u05d5\u05dd John Smith paid \u20ac1,250 at Acme Corp \U0001f469\u200d\U0001f4bb"
)


def parsed(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    assert moment.tzinfo is not None, f"{value} has no timezone"
    return moment


def test_status_after_extraction_shows_the_total_and_a_waiting_classification(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    posted = submit(client, "doc-1", LONGER)
    run_extraction(seeded, settings, posted["run_id"])
    status = get_json(client, "/documents/doc-1/status")
    assert status["status"] == "classifying"
    assert status["total_tokens"] == get_json(client, "/documents/doc-1/tokens")["total"] > 5
    assert 0 <= status["processed_count"] < status["total_tokens"]
    extraction, classification = status["extraction"], status["classification"]
    assert extraction["status"] == "succeeded" and extraction["duration_seconds"] is not None
    assert classification == {
        "status": "pending", "attempts": 0, "started_at": None, "ended_at": None,
        "duration_seconds": None, "last_error": None,
    }  # fmt: skip


def test_stage_timestamps_are_ordered_and_the_duration_is_their_difference(
    client: TestClient, completed_doc: str
) -> None:
    status = get_json(client, f"/documents/{completed_doc}/status")
    for stage in ("extraction", "classification"):
        started = parsed(status[stage]["started_at"])
        ended = parsed(status[stage]["ended_at"])
        elapsed = (ended - started).total_seconds()
        assert status[stage]["duration_seconds"] == pytest.approx(elapsed, abs=1e-6)
        assert elapsed >= 0
    extraction_end = parsed(status["extraction"]["ended_at"])
    assert extraction_end <= parsed(status["classification"]["started_at"])


def test_processed_count_equals_the_tokens_that_reached_a_final_status(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    posted = submit(client, "doc-1", LONGER)
    run_extraction(seeded, settings, posted["run_id"])
    for _ in range(2):
        status = get_json(client, "/documents/doc-1/status")
        pending = get_json(client, "/documents/doc-1/tokens", status="pending")["total"]
        assert status["processed_count"] + pending == status["total_tokens"]
        run_classification(seeded, settings, posted["run_id"])
    assert status["status"] == "completed" and pending == 0


def test_a_failed_run_counts_what_is_left_and_stays_readable(
    client: TestClient, auth_failed_doc: str
) -> None:
    status = get_json(client, f"/documents/{auth_failed_doc}/status")
    tokens = f"/documents/{auth_failed_doc}/tokens"
    classified = get_json(client, tokens, status="classified")["total"]
    unfinished = status["total_tokens"] - classified
    assert status["status"] == "failed" and unfinished > 0
    assert status["processed_count"] == classified
    assert status["classification"]["ended_at"] is not None
    assert get_json(client, tokens, limit=500)["total"] == status["total_tokens"]
    listed = get_json(client, "/documents")["items"][0]
    assert (listed["status"], listed["completed_at"] is not None) == ("failed", True)


def test_the_list_and_the_status_report_the_same_numbers_for_every_document(
    client: TestClient, process: Process, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    process("done", EXAMPLE)
    submit(client, "waiting", "Pending text.")
    run_extraction(seeded, settings, submit(client, "extracted", LONGER)["run_id"])
    listed = {item["document_id"]: item for item in get_json(client, "/documents")["items"]}
    assert set(listed) == {"done", "waiting", "extracted"}
    shared = ("run_number", "status", "size_bytes", "processed_count", "total_tokens",
              "failed_count")  # fmt: skip
    for document_id, item in listed.items():
        status = get_json(client, f"/documents/{document_id}/status")
        assert {key: item[key] for key in shared} == {key: status[key] for key in shared}
    assert {name: item["status"] for name, item in listed.items()} == {
        "done": "completed", "waiting": "pending", "extracted": "classifying",
    }  # fmt: skip


def test_list_timestamps_follow_the_current_run(client: TestClient, process: Process) -> None:
    process("doc-1", EXAMPLE)
    first = get_json(client, "/documents")["items"][0]
    assert parsed(first["created_at"]) <= parsed(first["completed_at"])
    submit(client, "doc-1", "Different text now.")
    second = get_json(client, "/documents")["items"][0]
    assert second["completed_at"] is None, "a rerun is not complete because the old run was"
    assert parsed(second["created_at"]) >= parsed(first["completed_at"])


def test_resubmitting_moves_a_document_to_the_top_of_the_list(client: TestClient) -> None:
    for name in ("a", "b", "c"):
        submit(client, name, f"Text of {name}.")
    order = [item["document_id"] for item in get_json(client, "/documents")["items"]]
    assert order == ["c", "b", "a"]
    submit(client, "a", "Changed text.")
    order = [item["document_id"] for item in get_json(client, "/documents")["items"]]
    assert order == ["a", "c", "b"]


def test_document_pages_cover_every_document_exactly_once(client: TestClient) -> None:
    names = [f"doc-{index:02d}" for index in range(7)]
    for name in names:
        submit(client, name, f"Text of {name}.")
    seen: list[str] = []
    for offset in range(0, 9, 3):
        page = get_json(client, "/documents", limit=3, offset=offset)
        assert (page["total"], page["limit"], page["offset"]) == (7, 3, offset)
        seen.extend(item["document_id"] for item in page["items"])
    assert seen == list(reversed(names))
    beyond = get_json(client, "/documents", limit=3, offset=70)
    assert beyond["items"] == [] and beyond["total"] == 7


@pytest.mark.parametrize(
    "query",
    ["limit=0", "limit=-1", "limit=501", "limit=ten", "limit=1.5", "limit=", "offset=-1",
     "offset=x", "offset=1e3", "offset="],
)  # fmt: skip
def test_bad_paging_of_the_document_list_is_422(client: TestClient, query: str) -> None:
    response = client.get(f"/documents?{query}")
    assert response.status_code == 422
    assert f"query.{query.split('=')[0]}" in error_of(response)["message"]


def test_the_document_list_accepts_its_limit_bounds(client: TestClient) -> None:
    submit(client, "doc-1", EXAMPLE)
    assert get_json(client, "/documents", limit=1)["limit"] == 1
    assert get_json(client, "/documents", limit=500)["limit"] == 500


def test_size_is_counted_in_bytes_and_text_comes_back_unchanged(client: TestClient) -> None:
    submit(client, "doc-1", UNICODE)
    assert len(UNICODE.encode()) > len(UNICODE)
    assert get_json(client, "/documents/doc-1/status")["size_bytes"] == len(UNICODE.encode())
    assert get_json(client, "/documents")["items"][0]["size_bytes"] == len(UNICODE.encode())
    assert get_json(client, "/documents/doc-1/text") == {
        "document_id": "doc-1", "run_number": 1, "text": UNICODE,
    }  # fmt: skip


def test_token_offsets_index_into_the_text_endpoint_even_with_unicode_and_pages(
    client: TestClient, process: Process
) -> None:
    process("doc-1", UNICODE)
    text = get_json(client, "/documents/doc-1/text")["text"]
    tokens = get_json(client, "/documents/doc-1/tokens", limit=500)["items"]
    found = {item["text"] for item in tokens}
    assert {"Maria Lopez", "John Smith", "Acme Corp"} <= found
    for item in tokens:
        assert text[item["char_start"] : item["char_end"]] == item["text"], item
    pages = {item["text"]: item["page_number"] for item in tokens}
    assert pages["Maria Lopez"] == 1 and pages["John Smith"] == 2


def test_the_text_endpoint_follows_a_rerun_before_any_worker_has_run(client: TestClient) -> None:
    submit(client, "doc-1", EXAMPLE)
    submit(client, "doc-1", LONGER)
    assert get_json(client, "/documents/doc-1/text") == {
        "document_id": "doc-1", "run_number": 2, "text": LONGER,
    }  # fmt: skip


def test_an_empty_document_completes_with_zero_tokens(client: TestClient, process: Process) -> None:
    for name, text in (("empty", ""), ("blank", " \n\t\f \n")):
        process(name, text)
        status = get_json(client, f"/documents/{name}/status")
        assert status["status"] == "completed", status
        assert (status["processed_count"], status["total_tokens"], status["failed_count"]) == (
            0, 0, 0,
        )  # fmt: skip
        assert get_json(client, f"/documents/{name}/tokens")["items"] == []
        assert get_json(client, f"/documents/{name}/text")["text"] == text


@pytest.mark.parametrize("suffix", ["status", "text", "tokens"])
def test_an_unknown_document_is_404_and_the_message_names_it(
    client: TestClient, completed_doc: str, suffix: str
) -> None:
    response = client.get(f"/documents/never-posted/{suffix}")
    assert response.status_code == 404
    error = error_of(response)
    assert error["code"] == "not_found" and "never-posted" in error["message"]


def test_an_absurd_document_offset_is_a_client_error(client: TestClient) -> None:
    assert client.get("/documents?offset=9223372036854775807").status_code == 200
    assert client.get("/documents?offset=9223372036854775808").status_code == 422
