"""Token queries and traces."""

from typing import Any

from fastapi.testclient import TestClient

from tests.integration.api.conftest import EXAMPLE, Process
from tests.support.stack import QueryValue


def items(
    client: TestClient, path: str = "/documents/doc-1/tokens", /, **params: QueryValue
) -> Any:
    response = client.get(path, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def texts(client: TestClient, **params: QueryValue) -> list[str]:
    return [item["text"] for item in items(client, **params)["items"]]


def test_tokens_filter_by_classification(client: TestClient, completed_doc: str) -> None:
    assert texts(client, classification="PERSON") == ["John Smith", "Maria Lopez"]
    assert texts(client, classification="ADDRESS") == ["123 Main St"]
    assert "Acme Corp" in texts(client, classification="COMPANY")
    assert texts(client, classification="LANGUAGE") == []


def test_token_item_has_the_documented_fields(client: TestClient, completed_doc: str) -> None:
    item = items(client, classification="ADDRESS")["items"][0]
    assert (
        item["text"] == "123 Main St"
        and EXAMPLE[item["char_start"] : item["char_end"]] == "123 Main St"
    )
    assert (item["nlp_entity_type"], item["nlp_confidence"]) == ("ADDRESS", "review")
    assert (item["status"], item["tier"], item["page_number"], item["sentence_number"]) == (
        "classified", 2, 1, 1,
    )  # fmt: skip
    assert 0 <= item["confidence"] <= 1 and item["reasoning"] and item["classified_at"]
    assert set(item) == {
        "id", "text", "nlp_entity_type", "char_start", "char_end", "page_number",
        "sentence_number", "nlp_confidence", "status", "tier", "classification", "confidence",
        "reasoning", "classified_at",
    }  # fmt: skip


def test_tokens_filter_by_page_status_band(client: TestClient, completed_doc: str) -> None:
    second_page = texts(client, page=2)
    assert "Maria Lopez" in second_page and "John Smith" not in second_page
    assert texts(client, status="pending") == []
    assert len(texts(client, status="classified")) == items(client)["total"]
    high = items(client, nlp_confidence="high")["items"]
    assert high and all(item["tier"] == 0 and item["confidence"] == 1.0 for item in high)
    assert texts(client, nlp_entity_type="ADDRESS") == ["123 Main St"]
    assert texts(client, classification="PERSON", page=1) == ["John Smith"]


def test_tokens_are_paged_in_document_order(client: TestClient, completed_doc: str) -> None:
    everything = items(client, limit=500)
    starts = [item["char_start"] for item in everything["items"]]
    assert starts == sorted(starts) and everything["total"] == len(starts)
    page = items(client, limit=2, offset=1)
    assert (page["total"], page["limit"], page["offset"]) == (len(starts), 2, 1)
    assert [item["char_start"] for item in page["items"]] == starts[1:3]


def test_cross_document_tokens(client: TestClient, process: Process) -> None:
    process("doc-a", "Maria Lopez works at Kestrel Systems.")
    process("doc-b", "Peter Novak works at Orion Industries.")
    people = items(client, "/tokens", classification="PERSON")
    assert sorted(item["text"] for item in people["items"]) == ["Maria Lopez", "Peter Novak"]
    assert {item["document_id"] for item in people["items"]} == {"doc-a", "doc-b"}
    assert items(client, "/documents/doc-a/tokens", classification="PERSON")["total"] == 1


def test_trace_returns_full_request_and_response(client: TestClient, completed_doc: str) -> None:
    token = items(client, classification="ADDRESS")["items"][0]
    trace = client.get(f"/tokens/{token['id']}/trace").json()
    assert trace["token_id"] == token["id"] and len(trace["calls"]) == 1
    call = trace["calls"][0]
    assert (call["provider"], call["tier"], call["outcome"]) == ("stub", 2, "ok")
    assert call["model"] == "claude-haiku-5-5" and call["prompt_name"] == "classify_v1"
    assert call["prompt_version"] == 1 and call["latency_ms"] >= 0
    assert call["input_tokens"] > 0 and call["output_tokens"] > 0
    assert token["id"] in str(call["request"]) and "123 Main St" in str(call["request"])
    assert token["id"] in str(call["response"])


def test_trace_of_a_rule_labelled_token_has_no_calls(
    client: TestClient, completed_doc: str
) -> None:
    token = items(client, nlp_confidence="high")["items"][0]
    assert client.get(f"/tokens/{token['id']}/trace").json()["calls"] == []
