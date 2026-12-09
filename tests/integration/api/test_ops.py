"""GET /ops/metrics over HTTP."""

from fastapi.testclient import TestClient

from docpipe.domain.metrics import OpsMetrics
from tests.integration.api.conftest import Process


def test_metrics_endpoint_reports_a_processed_document(
    client: TestClient, process: Process
) -> None:
    empty = client.get("/ops/metrics")
    assert empty.status_code == 200 and empty.json()["llm"] == {}
    process("doc-1")
    body = client.get("/ops/metrics").json()
    metrics = OpsMetrics.model_validate(body)
    assert metrics.stages["classification"].avg_duration_seconds is not None
    assert metrics.stages["extraction"].pending_jobs == 0
    total = client.get("/documents/doc-1/tokens").json()["total"]
    assert sum(metrics.tokens.by_status.values()) == total > 0
    assert sum(model.calls for model in metrics.llm.values()) >= 1
    assert set(body) == {"stages", "tokens", "llm"}, "counts and timings only, never text"
