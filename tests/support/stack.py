"""A live API and orchestrator, run as real processes against the test database."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import Engine, text

QueryValue = str | int | float | bool | None
DOCUMENTS = Path(__file__).resolve().parents[2] / "data" / "documents"
STACK_ENV = {
    "LLM_PROVIDER": "stub",
    "STUB_DELAY_MS": "400",
    "LEASE_SECONDS": "3",
    "HEARTBEAT_SECONDS": "1",
    "POLL_SECONDS": "0.3",
    "EXTRACTION_CONCURRENCY": "3",
    "CLASSIFICATION_CONCURRENCY": "3",
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def document(name: str) -> str:
    return (DOCUMENTS / f"{name}.txt").read_text(encoding="utf-8")


class Stack:
    def __init__(self, database_url: str, engine: Engine, log_dir: Path) -> None:
        self.engine = engine
        self._port = free_port()
        self.log_files = log_dir / "files"
        self.request_files = log_dir / "requests"
        self._env = {
            **os.environ,
            **STACK_ENV,
            "DATABASE_URL": database_url,
            "LOG_DIR": str(self.log_files),
            "REQUESTS_DIR": str(self.request_files),
        }
        self._logs = [(log_dir / name).open("w") for name in ("api.log", "orchestrator.log")]
        self._processes: list[subprocess.Popen[bytes]] = []
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{self._port}", timeout=10)

    def start(self) -> None:
        api = [
            sys.executable, "-m", "uvicorn", "--factory",
            "docpipe.entrypoints.api.app:create_app_from_env",
            "--port", str(self._port), "--log-level", "warning",
        ]  # fmt: skip
        orchestrator = [sys.executable, "-m", "docpipe.entrypoints.orchestrator"]
        for command, log in zip((api, orchestrator), self._logs, strict=True):
            self._processes.append(
                subprocess.Popen(command, env=self._env, stdout=log, stderr=subprocess.STDOUT)
            )
        self.wait_until(self._healthy, timeout=30, what="API to start")

    def stop(self) -> None:
        self.http.close()
        for process in reversed(self._processes):
            process.terminate()
        for process in self._processes:
            process.wait(timeout=15)
        for log in self._logs:
            log.close()

    def _healthy(self) -> bool:
        try:
            return self.http.get("/health").status_code == 200
        except httpx.TransportError:
            return False

    def wait_until(self, done: Callable[[], bool], timeout: float = 60, what: str = "") -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if done():
                return
            time.sleep(0.05)
        raise AssertionError(f"timed out after {timeout}s waiting for {what or done.__name__}")

    def post(self, document_id: str, body: str, force: bool = False) -> dict[str, Any]:
        payload = {"document_id": document_id, "text": body, "force": force}
        response = self.http.post("/process", json=payload)
        assert response.status_code == 202, response.text
        return dict(response.json())

    def status(self, document_id: str) -> dict[str, Any]:
        return dict(self.http.get(f"/documents/{document_id}/status").json())

    def tokens(self, document_id: str, **params: QueryValue) -> dict[str, Any]:
        query: dict[str, QueryValue] = {"limit": 500, **params}
        response = self.http.get(f"/documents/{document_id}/tokens", params=query)
        assert response.status_code == 200, response.text
        return dict(response.json())

    def wait_completed(self, document_id: str, timeout: float = 90) -> dict[str, Any]:
        self.wait_until(
            lambda: self.status(document_id)["status"] in ("completed", "failed"),
            timeout,
            f"{document_id} to finish",
        )
        final = self.status(document_id)
        assert final["status"] == "completed", final
        return final

    def sql(self, statement: str, **params: object) -> list[tuple[Any, ...]]:
        with self.engine.connect() as connection:
            return [tuple(row) for row in connection.execute(text(statement), params)]
