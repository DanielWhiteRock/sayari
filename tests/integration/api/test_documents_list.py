"""Listing documents, reading a document's text, and the browser UI."""

from fastapi.testclient import TestClient

from tests.integration.api.conftest import EXAMPLE, LONGER, Process


def test_documents_are_listed_newest_first_with_progress(
    client: TestClient, process: Process
) -> None:
    assert client.get("/documents").json() == {"total": 0, "limit": 50, "offset": 0, "items": []}
    process("doc-a", EXAMPLE)
    client.post("/process", json={"document_id": "doc-b", "text": "Pending text."})
    body = client.get("/documents").json()
    assert body["total"] == 2 and [item["document_id"] for item in body["items"]] == [
        "doc-b", "doc-a",
    ]  # fmt: skip
    done = body["items"][1]
    assert done["status"] == "completed" and done["processed_count"] == done["total_tokens"] > 0
    assert done["run_number"] == 1 and done["size_bytes"] == len(EXAMPLE)
    assert done["created_at"] <= done["completed_at"]
    assert body["items"][0]["status"] == "pending" and body["items"][0]["completed_at"] is None
    assert "text" not in done and "source_text" not in done


def test_document_list_shows_only_the_current_run_and_pages(client: TestClient) -> None:
    for name in ("a", "b", "c"):
        client.post("/process", json={"document_id": name, "text": f"Text {name}."})
    client.post("/process", json={"document_id": "a", "text": "Changed."})
    body = client.get("/documents", params={"limit": 2, "offset": 1}).json()
    assert (body["total"], body["limit"], body["offset"], len(body["items"])) == (3, 2, 1, 2)
    everything = client.get("/documents").json()["items"]
    assert {item["document_id"]: item["run_number"] for item in everything} == {
        "a": 2, "b": 1, "c": 1,
    }  # fmt: skip
    for query in ("limit=0", "limit=501", "offset=-1"):
        assert client.get(f"/documents?{query}").status_code == 422


def test_document_text_is_returned_for_the_current_run(client: TestClient) -> None:
    client.post("/process", json={"document_id": "doc-1", "text": EXAMPLE})
    assert client.get("/documents/doc-1/text").json() == {
        "document_id": "doc-1", "run_number": 1, "text": EXAMPLE,
    }  # fmt: skip
    client.post("/process", json={"document_id": "doc-1", "text": LONGER})
    assert client.get("/documents/doc-1/text").json()["text"] == LONGER
    assert client.get("/documents/missing/text").status_code == 404


def test_ui_is_served_with_a_strict_content_security_policy(client: TestClient) -> None:
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/ui/"
    page = client.get("/ui/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Document pipeline" in page.text
    policy = page.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "unsafe-inline" not in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    assert "<script>" not in page.text and "onclick=" not in page.text
    for asset in ("app.js", "app.css"):
        assert client.get(f"/ui/{asset}").status_code == 200
    assert "innerHTML" not in client.get("/ui/app.js").text


def test_ui_path_cannot_escape_the_static_directory(client: TestClient) -> None:
    for path in ("/ui/../app.py", "/ui/%2e%2e/%2e%2e/settings.py", "/ui/nope.js"):
        assert client.get(path).status_code == 404
