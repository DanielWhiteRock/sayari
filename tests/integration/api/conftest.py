"""API fixtures: an app on the test database and helpers to process a document in-process."""

import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
from docpipe.domain.enums import Stage
from docpipe.domain.errors import LlmAuthError
from docpipe.domain.ports import Classifier
from docpipe.entrypoints.api.app import create_app
from docpipe.entrypoints.wiring import build_classification, build_classifier, build_extraction
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings

EXAMPLE = "John Smith works at Acme Corp, located at 123 Main St."
LONGER = (
    f"{EXAMPLE} He paid $1,250.00 on 2025-01-31.\f"
    "Maria Lopez joined Northwind Holdings in Berlin. Revenue grew 12% to 48213 units."
)
Process = Callable[..., None]
ADMIN_TOKEN = "test-admin-token"


def make_settings(database_url: str, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "database_url": database_url,
        "llm_provider": "stub",
        "admin_api_token": ADMIN_TOKEN,
        # Every app starts by replaying its request folder: never share one between tests.
        "requests_dir": Path(tempfile.mkdtemp(prefix="requests-")),
    }
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]


@pytest.fixture
def settings(database_url: str, tmp_path: Path) -> Settings:
    return make_settings(database_url, requests_dir=tmp_path / "requests")


@pytest.fixture
def client(seeded: SqlUnitOfWork, settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client


class Unauthorised:
    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        raise LlmAuthError("401 invalid x-api-key")


@pytest.fixture
def process(seeded: SqlUnitOfWork, settings: Settings, client: TestClient) -> Process:
    """POST a document and run both stages in this process, like the workers would."""

    def run(
        document_id: str = "doc-1", text: str = LONGER, classifier: Classifier | None = None
    ) -> None:
        posted = client.post("/process", json={"document_id": document_id, "text": text})
        assert posted.status_code == 202, posted.text
        with seeded.begin() as tx:
            jobs = tx.jobs.for_run(posted.json()["run_id"])
        build_extraction(settings, seeded).execute(jobs[0].id, "test-worker")
        with seeded.begin() as tx:
            job = next(
                item for item in tx.jobs.for_run(posted.json()["run_id"])
                if item.stage is Stage.CLASSIFICATION
            )  # fmt: skip
        chosen = classifier or build_classifier(settings)
        build_classification(settings, seeded, chosen).execute(job.id, "test-worker")

    return run


@pytest.fixture
def completed_doc(process: Process) -> str:
    process()
    return "doc-1"


@pytest.fixture
def auth_failed_doc(process: Process) -> str:
    process(classifier=Unauthorised())
    return "doc-1"
