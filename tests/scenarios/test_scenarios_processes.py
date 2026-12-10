"""The orchestrator and seed commands as real processes: start, stop, restart, exit codes."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from docpipe.application.submission import SubmitDocument
from docpipe.entrypoints.seed import main as seed_main
from docpipe.entrypoints.seed import run as seed_run
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.seeds.loader import SeedReport
from docpipe.infrastructure.settings import Settings
from docpipe.infrastructure.system import SystemClock
from tests.support.api_extra import json_lines, process_is_gone
from tests.support.classification import rows
from tests.support.stack import STACK_ENV, document

Start = Callable[[], "subprocess.Popen[str]"]
STATUS = "select status from runs where document_id = :d order by run_number desc limit 1"
JOBS = (
    "select j.stage, j.status, j.attempts from jobs j join runs r on r.id = j.run_id"
    " where r.document_id = :d order by j.stage"
)
CALLS = "select count(*) from llm_calls"


def wait_until(done: Callable[[], bool], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if done():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out after {timeout}s waiting for {what}")


@pytest.fixture
def start(database_url: str, seeded: SqlUnitOfWork) -> Iterator[Start]:
    """Start orchestrator processes on the test database; any still running are killed after."""
    env = {**os.environ, **STACK_ENV, "DATABASE_URL": database_url}
    started: list[subprocess.Popen[str]] = []

    def run() -> "subprocess.Popen[str]":
        command = [sys.executable, "-m", "docpipe.entrypoints.orchestrator"]
        process = subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        started.append(process)
        return process

    yield run
    for process in started:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=15)


def stop(process: "subprocess.Popen[str]", signum: int = signal.SIGTERM) -> tuple[int, str]:
    process.send_signal(signum)
    output, _ = process.communicate(timeout=30)
    return process.returncode, output


def submit(uow: SqlUnitOfWork, document_id: str, text: str) -> str:
    return str(SubmitDocument(uow, SystemClock()).execute(document_id, text).run.id)


def classified_at(uow: SqlUnitOfWork) -> dict[object, object]:
    found = rows(uow, "select id, classified_at from tokens where status = 'classified'")
    return {token_id: when for token_id, when in found}


def status_of(uow: SqlUnitOfWork, document_id: str) -> str:
    return str(rows(uow, STATUS, d=document_id)[0][0])


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_the_orchestrator_processes_the_queue_and_stops_cleanly_on_a_signal(
    start: Start, seeded: SqlUnitOfWork, signum: int
) -> None:
    orchestrator = start()
    run_id = submit(seeded, "doc-1", document("small"))
    wait_until(lambda: status_of(seeded, "doc-1") == "completed", 60, "the document to complete")
    code, output = stop(orchestrator, signum)

    assert code == 0, output
    events = [line for line in json_lines(output) if "orchestrator" in line["event"]]
    assert [line["event"] for line in events] == ["orchestrator started", "orchestrator stopped"]
    assert events[0]["limits"] == {"extraction": 3, "classification": 3}
    spawned = {line["job_id"] for line in json_lines(output) if line["event"] == "worker spawned"}
    job_ids = {
        str(row[0]) for row in rows(seeded, "select id from jobs where run_id = :r", r=run_id)
    }
    assert spawned == job_ids and len(job_ids) == 2
    assert rows(seeded, JOBS, d="doc-1") == [
        ("classification", "succeeded", 1), ("extraction", "succeeded", 1),
    ]  # fmt: skip
    assert "John Smith" not in output and "Acme" not in output


def test_stopping_the_orchestrator_stops_its_worker_and_a_new_one_resumes_the_job(
    start: Start, seeded: SqlUnitOfWork
) -> None:
    first = start()
    submit(seeded, "doc-1", document("large"))
    wait_until(lambda: int(str(rows(seeded, CALLS)[0][0])) >= 2, 60, "two LLM calls")
    owner = str(rows(seeded, "select lease_owner from jobs where status = 'running'")[0][0])
    worker = int(owner.rpartition(":")[2])
    code, _ = stop(first)
    assert code == 0
    wait_until(lambda: process_is_gone(worker), 10, "the worker to stop with its orchestrator")

    finished_before = classified_at(seeded)
    calls_before = int(str(rows(seeded, CALLS)[0][0]))
    assert status_of(seeded, "doc-1") == "classifying"
    assert rows(seeded, JOBS, d="doc-1")[0] == ("classification", "running", 1)
    assert 0 < len(finished_before) < int(str(rows(seeded, "select count(*) from tokens")[0][0]))

    second = start()
    wait_until(lambda: status_of(seeded, "doc-1") == "completed", 90, "the resumed job to finish")
    code, output = stop(second)
    assert code == 0, output
    assert rows(seeded, JOBS, d="doc-1") == [
        ("classification", "succeeded", 2), ("extraction", "succeeded", 1),
    ]  # fmt: skip
    finished_after = classified_at(seeded)
    assert all(finished_after[token] == when for token, when in finished_before.items())
    assert rows(seeded, "select count(*) from tokens where status <> 'classified'") == [(0,)]
    assert int(str(rows(seeded, CALLS)[0][0])) > calls_before
    respawned = [line for line in json_lines(output) if line["event"] == "worker spawned"]
    assert len(respawned) == 1, "only the unfinished classification job was started again"


def test_an_orchestrator_that_cannot_reach_the_database_keeps_polling(tmp_path: Path) -> None:
    dead = "postgresql+psycopg://nobody:secret-pw@127.0.0.1:1/none"
    env = {**os.environ, **STACK_ENV, "DATABASE_URL": dead, "PYTHONUNBUFFERED": "1"}
    command = [sys.executable, "-m", "docpipe.entrypoints.orchestrator"]
    log = tmp_path / "orchestrator.log"

    def failed_ticks() -> list[dict[str, Any]]:
        return [
            line
            for line in json_lines(log.read_text())
            if line["event"] == "database unavailable" and line["level"] == "critical"
        ]

    with log.open("w") as sink:
        process = subprocess.Popen(command, env=env, stdout=sink, stderr=subprocess.STDOUT)
        try:
            wait_until(lambda: len(failed_ticks()) >= 3, 60, "three failed polls")
            assert process.poll() is None, "it must keep running through an outage"
        finally:
            process.send_signal(signal.SIGTERM)
            code = process.wait(timeout=30)
    output = log.read_text()
    assert code == 0, output
    events = [line["event"] for line in json_lines(output)]
    assert events[0] == "orchestrator started" and events[-1] == "orchestrator stopped"
    assert all(line["error_type"] for line in failed_ticks())
    assert "secret-pw" not in output and "Traceback" not in output


def test_the_seed_command_migrates_loads_once_and_is_safe_to_repeat(
    uow: SqlUnitOfWork, database_url: str, seeds_dir: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    settings = Settings(_env_file=None, database_url=database_url, seeds_dir=seeds_dir)
    first = seed_run(settings)
    assert first.prompts_inserted == 2 and first.ruleset_inserted and first.ladder_inserted
    assert first.golden_cases >= 50
    counts_sql = (
        "select (select count(*) from prompts), (select count(*) from entity_ruler_patterns),"
        " (select count(*) from escalation_tiers), (select count(*) from golden_set)"
    )
    loaded = rows(uow, counts_sql)

    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("SEEDS_DIR", str(seeds_dir))
    capsys.readouterr()
    seed_main()
    printed = capsys.readouterr().out
    report = SeedReport.model_validate_json(printed)
    assert (report.prompts_inserted, report.ruleset_inserted, report.ladder_inserted) == (
        0, False, False,
    )  # fmt: skip
    assert rows(uow, counts_sql) == loaded
    run = SubmitDocument(uow, SystemClock()).execute("doc-1", "A seeded database accepts work.").run
    assert (run.ruleset_version, run.ladder_version) == (1, 1)
