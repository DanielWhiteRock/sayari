"""The worker as a real subprocess: one job, then exit."""

import json
import os
import subprocess
import sys
from typing import cast
from uuid import UUID, uuid4

import pytest

from docpipe.application.submission import SubmitDocument
from docpipe.domain.enums import JobStatus, RunStatus, Stage
from docpipe.entrypoints.worker import Heartbeat
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.classification import LEASE, rows, run_of
from tests.support.fakes import FakeClock

TEXT = "John Smith works at Acme Corp, located at 123 Main St. He paid $1,250.00 on 2025-01-31."
SECRET = "sk-ant-not-a-real-key"


def worker(
    database_url: str, stage: str, job_id: UUID, **extra: str
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "DATABASE_URL": database_url,
        "LLM_PROVIDER": "stub",
        "ANTHROPIC_API_KEY": SECRET,
        "HEARTBEAT_SECONDS": "1",
        **extra,
    }
    command = [sys.executable, "-m", "docpipe.entrypoints.worker", stage, "--job-id", str(job_id)]
    return subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=120, check=False
    )


def submit(uow: SqlUnitOfWork) -> tuple[UUID, UUID]:
    run = SubmitDocument(uow, FakeClock()).execute("doc-1", TEXT).run
    with uow.begin() as tx:
        return run.id, tx.jobs.for_run(run.id)[0].id


def test_worker_cli_runs_a_job_end_to_end(seeded: SqlUnitOfWork, database_url: str) -> None:
    run_id, extraction_job = submit(seeded)
    done = worker(database_url, "extract", extraction_job)
    assert done.returncode == 0, done.stderr
    with seeded.begin() as tx:
        jobs = {job.stage: job for job in tx.jobs.for_run(run_id)}
    assert jobs[Stage.EXTRACTION].status is JobStatus.SUCCEEDED
    found = {row[0]: row[1] for row in rows(seeded, "select text, nlp_entity_type from tokens")}
    assert found["John Smith"] == "PERSON" and found["123 Main St"] == "ADDRESS"
    assert worker(database_url, "classify", jobs[Stage.CLASSIFICATION].id).returncode == 0
    after = run_of(seeded, run_id)
    assert after.status is RunStatus.COMPLETED and after.processed_count == after.total_tokens
    pairs = rows(seeded, "select text, classification from tokens")
    labels = dict(cast(list[tuple[str, str]], pairs))
    assert labels["Acme Corp"] == "COMPANY" and labels["$1,250.00"] == "MONEY"


def test_worker_logs_are_json_with_ids_and_no_document_text_or_secrets(
    seeded: SqlUnitOfWork, database_url: str
) -> None:
    run_id, job_id = submit(seeded)
    done = worker(database_url, "extract", job_id)
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    assert lines, done.stderr
    finished = next(line for line in lines if line["event"] == "job finished")
    assert finished["job_id"] == str(job_id) and finished["run_id"] == str(run_id)
    assert finished["document_id"] == "doc-1" and finished["stage"] == "extraction"
    output = done.stdout + done.stderr
    assert "John Smith" not in output and "Acme" not in output and SECRET not in output


def test_worker_cli_exits_zero_for_unclaimable_job(
    seeded: SqlUnitOfWork, database_url: str
) -> None:
    assert worker(database_url, "extract", uuid4()).returncode == 0


def test_worker_cli_exits_one_when_the_database_is_unreachable() -> None:
    done = worker("postgresql+psycopg://nobody:x@127.0.0.1:1/none", "extract", uuid4())
    assert done.returncode == 1
    assert "x@127.0.0.1" not in done.stdout + done.stderr


def test_missing_api_key_fails_the_job_with_a_message_the_client_can_read(
    seeded: SqlUnitOfWork, database_url: str
) -> None:
    run_id, extraction_job = submit(seeded)
    worker(database_url, "extract", extraction_job)
    with seeded.begin() as tx:
        job = next(j for j in tx.jobs.for_run(run_id) if j.stage is Stage.CLASSIFICATION)
    done = worker(database_url, "classify", job.id, LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="")
    assert done.returncode == 1
    with seeded.begin() as tx:
        failed = tx.jobs.get(job.id)
    assert failed.status is JobStatus.FAILED
    assert failed.last_error is not None and "ANTHROPIC_API_KEY" in failed.last_error
    assert run_of(seeded, run_id).status is RunStatus.FAILED


def test_extraction_stage_ignores_a_classification_job(
    seeded: SqlUnitOfWork, database_url: str
) -> None:
    run_id, extraction_job = submit(seeded)
    worker(database_url, "extract", extraction_job)
    with seeded.begin() as tx:
        job = next(j for j in tx.jobs.for_run(run_id) if j.stage is Stage.CLASSIFICATION)
    assert worker(database_url, "extract", job.id).returncode == 0
    with seeded.begin() as tx:
        assert tx.jobs.get(job.id).status is JobStatus.PENDING


def test_worker_cli_rejects_an_unknown_stage(database_url: str) -> None:
    assert worker(database_url, "summarise", uuid4()).returncode == 2


@pytest.fixture
def claimed(seeded: SqlUnitOfWork) -> tuple[UUID, FakeClock]:
    clock = FakeClock()
    _, job_id = submit(seeded)
    with seeded.begin() as tx:
        tx.jobs.claim(job_id, "me", clock.now(), LEASE)
    return job_id, clock


def test_heartbeat_extends_the_lease(
    seeded: SqlUnitOfWork, claimed: tuple[UUID, FakeClock]
) -> None:
    job_id, clock = claimed
    beat = Heartbeat(seeded, job_id, "me", clock, LEASE, interval=1)
    clock.advance(10)
    assert beat.beat_once() is True
    with seeded.begin() as tx:
        expires = tx.jobs.get(job_id).lease_expires_at
    assert expires is not None and (expires - clock.now()).total_seconds() == LEASE


def test_heartbeat_reports_a_lost_lease_only_after_it_was_held(
    seeded: SqlUnitOfWork, claimed: tuple[UUID, FakeClock]
) -> None:
    job_id, clock = claimed
    stranger = Heartbeat(seeded, job_id, "someone-else", clock, LEASE, interval=1)
    assert stranger.beat_once() is False and stranger.lost is False
    mine = Heartbeat(seeded, job_id, "me", clock, LEASE, interval=1)
    assert mine.beat_once() is True and mine.lost is False
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(tx.jobs.get(job_id).run_id, clock.now())
    assert mine.beat_once() is False and mine.lost is True


def test_heartbeat_survives_a_database_error(claimed: tuple[UUID, FakeClock]) -> None:
    from sqlalchemy import create_engine

    job_id, clock = claimed
    broken = SqlUnitOfWork(create_engine("postgresql+psycopg://nobody:x@127.0.0.1:1/none"))
    assert Heartbeat(broken, job_id, "me", clock, LEASE, interval=1).beat_once() is False
