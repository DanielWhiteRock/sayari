"""Operational endpoints and logs: numbers and ids only, never document content or secrets."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import ADMIN_TOKEN, LONGER, Process, make_settings
from tests.support.api_extra import assert_no_internals, error_of, get_json, run_extraction, submit

DEAD_URL = "postgresql+psycopg://nobody:secret-pw@127.0.0.1:1/none?connect_timeout=1"
SECRET_TEXT = "Confidential: Helena Voss will acquire Borealis Mining for $9,400,000."
PRIVATE = ("Helena", "Voss", "Borealis", "9,400,000", "Confidential")


@pytest.fixture
def broken() -> Iterator[TestClient]:
    with TestClient(create_app(make_settings(DEAD_URL)), raise_server_exceptions=False) as client:
        yield client


def test_metrics_count_the_queue_as_documents_move_through_it(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    posted = [submit(client, f"doc-{index}", LONGER) for index in range(3)]
    stages = get_json(client, "/ops/metrics")["stages"]
    assert stages["extraction"]["pending_jobs"] == 3
    assert stages["extraction"]["oldest_pending_seconds"] >= 0
    assert stages["classification"]["pending_jobs"] == 0
    assert stages["classification"]["oldest_pending_seconds"] is None

    run_extraction(seeded, settings, posted[0]["run_id"])
    stages = get_json(client, "/ops/metrics")["stages"]
    assert (stages["extraction"]["pending_jobs"], stages["classification"]["pending_jobs"]) == (
        2,
        1,
    )
    assert stages["extraction"]["avg_duration_seconds"] >= 0
    assert stages["extraction"]["avg_queue_wait_seconds"] >= 0


def test_metrics_token_counts_match_the_token_endpoint(
    client: TestClient, completed_doc: str, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    run_extraction(seeded, settings, submit(client, "second", LONGER)["run_id"])
    tokens = get_json(client, "/ops/metrics")["tokens"]
    for status in ("classified", "pending"):
        assert (
            tokens["by_status"].get(status, 0)
            == get_json(client, "/tokens", status=status)["total"]
        )
    for band in ("high", "low", "review"):
        listed = get_json(client, "/tokens", nlp_confidence=band)["total"]
        assert tokens["by_band"].get(band, 0) == listed
    total = get_json(client, "/tokens")["total"]
    assert sum(tokens["by_status"].values()) == sum(tokens["by_tier"].values()) == total


def test_metrics_forget_a_superseded_run(client: TestClient, completed_doc: str) -> None:
    assert sum(get_json(client, "/ops/metrics")["tokens"]["by_status"].values()) > 0
    submit(client, completed_doc, "Entirely new text.")
    metrics = get_json(client, "/ops/metrics")
    assert sum(metrics["tokens"]["by_status"].values()) == 0
    assert metrics["stages"]["extraction"]["pending_jobs"] == 1


def test_metrics_report_a_failed_job_and_the_failed_calls(
    client: TestClient, auth_failed_doc: str
) -> None:
    metrics = get_json(client, "/ops/metrics")
    assert metrics["stages"]["classification"]["failed_jobs"] == 1
    assert metrics["stages"]["extraction"]["failed_jobs"] == 0
    outcomes: dict[str, int] = {}
    for model in metrics["llm"].values():
        for outcome, count in model["by_outcome"].items():
            outcomes[outcome] = outcomes.get(outcome, 0) + count
    assert outcomes.get("error", 0) >= 1 and outcomes.get("ok", 0) == 0


def test_metrics_and_health_carry_no_document_ids_text_or_secrets(
    client: TestClient, process: Process
) -> None:
    process("very-private-document-id", SECRET_TEXT)
    for path in ("/ops/metrics", "/health"):
        body = client.get(path).text
        assert "very-private-document-id" not in body and ADMIN_TOKEN not in body
        assert not any(word in body for word in PRIVATE), path


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/health"),
        ("GET", "/ops/metrics"),
        ("GET", "/documents"),
        ("GET", "/documents/doc-1/text"),
        ("GET", "/documents/doc-1/tokens"),
        ("GET", "/tokens/00000000-0000-0000-0000-000000000000/trace"),
        ("GET", "/admin/config"),
        ("POST", "/admin/prompts"),
    ],
)
def test_every_route_that_needs_the_database_is_503_with_retry_after_when_it_is_down(
    broken: TestClient, method: str, path: str
) -> None:
    body = {"name": "classify_v1", "kind": "classification", "template": "Classify."}
    response = broken.request(
        method, path, json=body if method == "POST" else None,
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )  # fmt: skip
    assert response.status_code == 503, response.text
    assert response.headers["retry-after"] == "5"
    assert error_of(response) == {
        "code": "service_unavailable",
        "message": "The database is not reachable. Try again shortly.",
    }
    assert_no_internals(response)
    assert "secret-pw" not in response.text and "127.0.0.1" not in response.text


def test_a_database_outage_is_logged_by_error_type_without_the_connection_string(
    broken: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    broken.post("/process", json={"document_id": "doc-1", "text": SECRET_TEXT})
    logged = capsys.readouterr()
    output = logged.out + logged.err
    assert "database unavailable" in output and "OperationalError" in output
    down = [line for line in output.splitlines() if "database unavailable" in line]
    assert down and all("critical" in line for line in down), down
    assert "secret-pw" not in output and "nobody" not in output
    assert not any(word in output for word in PRIVATE)


def test_requests_that_fail_validation_log_nothing_about_the_input(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    client.post("/process", json={"document_id": "bad id", "text": SECRET_TEXT})
    client.post("/process", json={"document_id": "doc-1", "text": SECRET_TEXT + "\x00"})
    client.get("/documents/doc-1/tokens", params={"classification": "Helena Voss"})
    client.get("/admin/config", headers={"X-Admin-Token": "Borealis-guess"})
    logged = capsys.readouterr()
    assert not any(word in logged.out + logged.err for word in PRIVATE)


def test_processing_a_document_in_full_logs_none_of_its_text(
    client: TestClient, process: Process, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    process("doc-1", SECRET_TEXT)
    tokens = get_json(client, "/documents/doc-1/tokens", limit=500)["items"]
    assert {"Helena Voss", "Borealis Mining"} <= {item["text"] for item in tokens}
    for item in tokens[:3]:
        client.get(f"/tokens/{item['id']}/trace")
    client.get("/documents/doc-1/text")
    logged = capsys.readouterr()
    assert not any(word in logged.out + logged.err for word in PRIVATE)
