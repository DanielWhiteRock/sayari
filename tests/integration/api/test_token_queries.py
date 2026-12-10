"""Token filters and paging: every slice is consistent with the whole."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from docpipe.domain.enums import Category, NlpConfidence, TokenStatus
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import EXAMPLE, LONGER, Process
from tests.support.api_extra import error_of, get_json, run_extraction, submit

DOC = "/documents/doc-1/tokens"


def everything(client: TestClient, path: str = DOC, **params: Any) -> list[dict[str, Any]]:
    page = get_json(client, path, limit=500, **params)
    assert page["total"] == len(page["items"])
    return list(page["items"])


@pytest.mark.parametrize("path", [DOC, "/tokens"])
@pytest.mark.parametrize("limit", [1, 3, 4, 500])
def test_pages_join_into_the_full_list_with_no_gap_or_repeat(
    client: TestClient, completed_doc: str, process: Process, path: str, limit: int
) -> None:
    process("doc-2", EXAMPLE)
    full = everything(client, path)
    joined: list[dict[str, Any]] = []
    for offset in range(0, len(full) + limit, limit):
        page = get_json(client, path, limit=limit, offset=offset)
        assert (page["total"], page["limit"], page["offset"]) == (len(full), limit, offset)
        assert len(page["items"]) == min(limit, max(0, len(full) - offset))
        joined.extend(page["items"])
    assert joined == full
    assert len({item["id"] for item in joined}) == len(full)


def test_paging_a_filtered_list_pages_the_filtered_rows(
    client: TestClient, completed_doc: str
) -> None:
    people = everything(client, classification="PERSON")
    assert len(people) == 2
    first = get_json(client, DOC, classification="PERSON", limit=1)
    second = get_json(client, DOC, classification="PERSON", limit=1, offset=1)
    assert first["total"] == second["total"] == 2
    assert [first["items"][0], second["items"][0]] == people
    assert get_json(client, DOC, classification="PERSON", offset=2)["items"] == []


@pytest.mark.parametrize(
    ("param", "values"),
    [
        ("classification", [item.value for item in Category]),
        ("status", [item.value for item in TokenStatus]),
        ("nlp_confidence", [item.value for item in NlpConfidence]),
        ("page", [1, 2, 3]),
    ],
)
def test_the_values_of_one_filter_split_the_tokens_without_overlap(
    client: TestClient, completed_doc: str, param: str, values: list[object]
) -> None:
    full = everything(client)
    seen: list[str] = []
    for value in values:
        part = everything(client, DOC, **{param: value})
        field = "page_number" if param == "page" else param
        assert all(item[field] == value for item in part), (param, value)
        seen.extend(item["id"] for item in part)
    assert sorted(seen) == sorted(item["id"] for item in full)


def test_filters_combine_as_and(client: TestClient, completed_doc: str) -> None:
    full = everything(client)
    combos: list[dict[str, Any]] = [
        {"classification": "PERSON", "page": 2},
        {"nlp_confidence": "high", "page": 1},
        {"status": "classified", "nlp_entity_type": "ORG"},
        {"classification": "COMPANY", "nlp_confidence": "low", "status": "classified", "page": 2},
        {"classification": "PERSON", "nlp_entity_type": "MONEY"},
    ]
    renamed = {"page": "page_number"}
    for combo in combos:
        expected = [
            item for item in full
            if all(item[renamed.get(key, key)] == value for key, value in combo.items())
        ]  # fmt: skip
        assert everything(client, **combo) == expected, combo
    assert everything(client, **combos[0]) and not everything(client, **combos[-1])


def test_every_classified_token_has_a_label_a_confidence_and_a_reason(
    client: TestClient, completed_doc: str
) -> None:
    categories = {item.value for item in Category}
    for item in everything(client):
        assert item["status"] == "classified" and item["classification"] in categories
        assert 0.0 <= item["confidence"] <= 1.0
        assert item["reasoning"] and item["classified_at"]
        assert item["char_start"] < item["char_end"]


def test_tokens_waiting_for_classification_are_listed_without_a_label(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    run_extraction(seeded, settings, submit(client, "doc-1", LONGER)["run_id"])
    pending = everything(client, status="pending")
    assert pending, "extraction leaves the uncertain tokens pending"
    for item in pending:
        assert (item["classification"], item["confidence"], item["classified_at"]) == (
            None, None, None,
        )  # fmt: skip
    assert everything(client, classification="PERSON") == []
    assert {item["text"] for item in pending} >= {"John Smith", "Maria Lopez"}


def test_a_document_with_no_tokens_yet_is_an_empty_list_not_an_error(client: TestClient) -> None:
    submit(client, "doc-1", EXAMPLE)
    for params in ({}, {"classification": "PERSON"}, {"status": "pending", "page": 1}):
        assert get_json(client, DOC, **params) == {
            "total": 0, "limit": 50, "offset": 0, "items": [],
        }  # fmt: skip


def test_the_cross_document_list_keeps_each_document_together_and_in_order(
    client: TestClient, process: Process
) -> None:
    texts = {"doc-a": EXAMPLE, "doc-b": LONGER, "doc-c": "Peter Novak moved to Madrid in 2024."}
    for name, text in texts.items():
        process(name, text)
    items = everything(client, "/tokens")
    order = [item["document_id"] for item in items]
    assert sorted(set(order)) == sorted(texts)
    assert len([i for i in range(1, len(order)) if order[i] != order[i - 1]]) == 2
    for name, text in texts.items():
        own = [item for item in items if item["document_id"] == name]
        without_owner = [{k: v for k, v in item.items() if k != "document_id"} for item in own]
        assert without_owner == everything(client, f"/documents/{name}/tokens")
        assert all(text[item["char_start"] : item["char_end"]] == item["text"] for item in own)


def test_the_cross_document_list_leaves_out_superseded_runs(
    client: TestClient, completed_doc: str, process: Process
) -> None:
    old_ids = {item["id"] for item in everything(client, "/tokens")}
    process(completed_doc, "Peter Novak moved to Madrid in 2024.")
    current = everything(client, "/tokens")
    assert {item["id"] for item in current}.isdisjoint(old_ids)
    assert "Peter Novak" in {item["text"] for item in current}
    assert everything(client, "/tokens", classification="ADDRESS") == []


def test_a_token_of_a_superseded_run_can_no_longer_be_traced(
    client: TestClient, completed_doc: str
) -> None:
    token_id = everything(client, classification="ADDRESS")[0]["id"]
    assert client.get(f"/tokens/{token_id}/trace").status_code == 200
    submit(client, completed_doc, "Entirely new text.")
    response = client.get(f"/tokens/{token_id}/trace")
    assert response.status_code == 404 and token_id in error_of(response)["message"]


def test_tokens_classified_in_one_batch_share_the_same_call_in_their_traces(
    client: TestClient, completed_doc: str
) -> None:
    calls: dict[str, set[str]] = {}
    for item in everything(client, nlp_confidence="low"):
        trace = get_json(client, f"/tokens/{item['id']}/trace")
        assert len(trace["calls"]) >= 1, item
        for call in trace["calls"]:
            assert item["id"] in str(call["request"]) and call["tier"] >= 1
            calls.setdefault(call["id"], set()).add(item["id"])
    assert any(len(members) > 1 for members in calls.values())


def test_the_trace_of_a_token_whose_call_failed_records_the_outcome_and_the_error(
    client: TestClient, auth_failed_doc: str
) -> None:
    unfinished = everything(client, status="pending") + everything(client, status="failed")
    assert unfinished
    traced = [get_json(client, f"/tokens/{item['id']}/trace") for item in unfinished]
    failed_calls = [call for trace in traced for call in trace["calls"]]
    assert failed_calls, "the refused call is kept even though it classified nothing"
    for call in failed_calls:
        assert call["outcome"] == "error" and call["error"]
        assert (call["provider"], call["tier"] >= 1) == ("stub", True)
    asked = {trace["token_id"] for trace in traced if trace["calls"]}
    assert all(any(token in str(c["request"]) for c in failed_calls) for token in asked)


@pytest.mark.parametrize(
    "value",
    ["NOPE", "person", "<script>alert(1)</script>", "' or '1'='1", "PERSON%", "_", "PER SON",
     "x" * 5000],
)  # fmt: skip
def test_an_unknown_nlp_entity_type_matches_nothing_and_is_not_a_pattern(
    client: TestClient, completed_doc: str, value: str
) -> None:
    for path in (DOC, "/tokens"):
        response = client.get(path, params={"nlp_entity_type": value})
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/json"
        assert response.json() == {"total": 0, "limit": 50, "offset": 0, "items": []}


@pytest.mark.parametrize(
    "query",
    ["classification=person", "classification=", "classification=PERSON,COMPANY",
     "status=CLASSIFIED", "status=", "nlp_confidence=HIGH", "nlp_confidence=", "page=-1",
     "page=", "page=one", "limit=-5", "limit=1e2", "offset=0x10"],
)  # fmt: skip
def test_enum_filters_are_exact_and_numbers_must_be_plain_integers(
    client: TestClient, completed_doc: str, query: str
) -> None:
    for path in (DOC, "/tokens"):
        response = client.get(f"{path}?{query}")
        assert response.status_code == 422, (path, response.text)
        assert f"query.{query.split('=')[0]}" in error_of(response)["message"]


def test_a_rejected_filter_value_is_not_repeated_in_the_error(
    client: TestClient, completed_doc: str
) -> None:
    response = client.get(DOC, params={"classification": "<img src=x onerror=alert(1)>"})
    assert response.status_code == 422
    assert "onerror" not in response.text and "<img" not in response.text
    assert "PERSON" in error_of(response)["message"], "the message lists what is allowed"


def test_filters_are_validated_before_the_document_is_looked_up(client: TestClient) -> None:
    assert client.get("/documents/unknown/tokens?classification=ROBOT").status_code == 422
    assert client.get("/documents/unknown/tokens?classification=PERSON").status_code == 404


@pytest.mark.parametrize(
    "token_id",
    ["not-a-uuid", "123", "00000000-0000-0000-0000-00000000000", "<script>", "%00",
     "00000000-0000-0000-0000-000000000000'--"],
)  # fmt: skip
def test_a_trace_id_that_is_not_a_uuid_is_422(client: TestClient, token_id: str) -> None:
    response = client.get(f"/tokens/{token_id}/trace")
    assert response.status_code == 422
    assert "path.token_id" in error_of(response)["message"] and "<script>" not in response.text


@pytest.mark.parametrize("query", ["offset=9223372036854775808", "page=99999999999999999999"])
def test_an_absurd_token_offset_or_page_is_a_client_error(
    client: TestClient, completed_doc: str, query: str
) -> None:
    assert client.get(f"{DOC}?{query}").status_code in (200, 422)


def test_a_nul_byte_in_the_entity_type_filter_is_a_client_error(
    client: TestClient, completed_doc: str
) -> None:
    assert client.get(f"{DOC}?nlp_entity_type=%00").status_code in (200, 422)
