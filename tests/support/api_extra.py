"""Shared helpers for the API tests: the error envelope, raw bodies and stage runners."""

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from fastapi.testclient import TestClient
from httpx2 import Response
from sqlalchemy import Engine, text

from docpipe.domain.enums import Stage
from docpipe.entrypoints.wiring import build_classification, build_classifier, build_extraction
from docpipe.infrastructure.db.tables import metadata
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.seeds.loader import load_seeds
from docpipe.infrastructure.settings import Settings
from tests.support.stack import Stack

JSON = {"content-type": "application/json"}


class Reply(Protocol):
    """What these helpers read from a response, whichever HTTP client produced it."""

    @property
    def text(self) -> str: ...
    @property
    def headers(self) -> Mapping[str, str]: ...
    def json(self, **kwargs: Any) -> Any: ...


INTERNALS = ("Traceback", "sqlalchemy", "psycopg", "site-packages", 'File "', "docpipe.")


def error_of(response: Reply) -> dict[str, str]:
    """The error of a response, after checking it is the one documented envelope."""
    assert response.headers["content-type"] == "application/json", response.headers
    body = response.json()
    assert set(body) == {"error"}, body
    assert set(body["error"]) == {"code", "message"}, body
    error: dict[str, str] = body["error"]
    assert isinstance(error["code"], str) and isinstance(error["message"], str)
    return error


def assert_no_internals(response: Reply) -> None:
    """Nothing in the body tells a caller how the service is built."""
    for marker in INTERNALS:
        assert marker not in response.text, (marker, response.text[:300])


def post_raw(client: TestClient, body: bytes, path: str = "/process", **headers: str) -> Response:
    return client.post(path, content=body, headers={**JSON, **headers})


def submit(client: TestClient, document_id: str, body: str, **extra: object) -> dict[str, Any]:
    response = client.post("/process", json={"document_id": document_id, "text": body, **extra})
    assert response.status_code == 202, response.text
    return dict(response.json())


def get_json(client: TestClient, path: str, **params: Any) -> dict[str, Any]:
    response = client.get(path, params=params)
    assert response.status_code == 200, response.text
    return dict(response.json())


def job_of_stage(uow: SqlUnitOfWork, run_id: str, stage: Stage) -> UUID:
    with uow.begin() as tx:
        return next(job.id for job in tx.jobs.for_run(UUID(run_id)) if job.stage is stage)


def run_extraction(uow: SqlUnitOfWork, settings: Settings, run_id: str) -> None:
    """Run the extraction stage of a run in this process, as its worker would."""
    job_id = job_of_stage(uow, run_id, Stage.EXTRACTION)
    build_extraction(settings, uow).execute(job_id, "test-extractor")


def run_classification(uow: SqlUnitOfWork, settings: Settings, run_id: str) -> None:
    """Run the classification stage of an extracted run in this process."""
    job_id = job_of_stage(uow, run_id, Stage.CLASSIFICATION)
    build_classification(settings, uow, build_classifier(settings)).execute(job_id, "test-worker")


@contextmanager
def running_stack(
    database_url: str, engine: Engine, seeds_dir: Path, log_dir: Path
) -> Iterator[Stack]:
    """A freshly seeded database with a live API and orchestrator logging into log_dir."""
    names = ", ".join(table.name for table in metadata.sorted_tables)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {names} CASCADE"))
    load_seeds(SqlUnitOfWork(engine), seeds_dir)
    stack = Stack(database_url, engine, log_dir)
    stack.start()
    try:
        yield stack
    finally:
        stack.stop()


def json_lines(output: str) -> list[dict[str, Any]]:
    """The structured log lines in a process's output; anything else is skipped."""
    lines = []
    for line in output.splitlines():
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "event" in parsed:
            lines.append(parsed)
    return lines


def process_is_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def worker_pid(stack: Stack, document_id: str, stage: str) -> int | None:
    """The process holding the document's running job of a stage, if there is one."""
    found = stack.sql(
        "select j.lease_owner from jobs j join runs r on r.id = j.run_id"
        " join documents d on d.current_run_id = r.id"
        " where d.id = :d and j.stage = :s and j.status = 'running'",
        d=document_id,
        s=stage,
    )
    return int(str(found[0][0]).rpartition(":")[2]) if found else None
