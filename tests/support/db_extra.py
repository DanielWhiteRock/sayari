"""Helpers for the database tests: submitted documents, row counts and lock control."""

import time
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from docpipe.application.submission import SubmitDocument
from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.enums import NlpConfidence, Stage
from docpipe.domain.records import JobRecord, RunRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW
from tests.support.fakes import FakeClock

LEASE = 15


def later(seconds: float) -> datetime:
    return NOW + timedelta(seconds=seconds)


def submit(
    uow: SqlUnitOfWork,
    document_id: str = "doc-1",
    body: str = "Some text.",
    at: datetime = NOW,
    force: bool = False,
) -> RunRecord:
    """Submit a document through the real use case. Needs a seeded database."""
    return SubmitDocument(uow, FakeClock(at)).execute(document_id, body, force).run


def submit_jobs(uow: SqlUnitOfWork, count: int) -> list[UUID]:
    """Submit `count` documents one second apart; their extraction jobs, oldest first."""
    job_ids = []
    for index in range(count):
        run = submit(uow, f"doc-{index}", "Text.", at=later(index))
        job_ids.append(job_of(uow, run.id).id)
    return job_ids


def job_of(uow: SqlUnitOfWork, run_id: UUID, stage: Stage = Stage.EXTRACTION) -> JobRecord:
    with uow.begin() as tx:
        return next(job for job in tx.jobs.for_run(run_id) if job.stage is stage)


def get_job(uow: SqlUnitOfWork, job_id: UUID) -> JobRecord:
    with uow.begin() as tx:
        return tx.jobs.get(job_id)


def claim(
    uow: SqlUnitOfWork, job_id: UUID, owner: str, at: datetime = NOW, lease: int = LEASE
) -> JobRecord | None:
    with uow.begin() as tx:
        return tx.jobs.claim(job_id, owner, at, lease)


def claimable(uow: SqlUnitOfWork, at: datetime, stage: Stage = Stage.EXTRACTION) -> list[UUID]:
    with uow.begin() as tx:
        return [job.id for job in tx.jobs.claimable(stage, at, 100)]


def entity(start: int, length: int = 5, **overrides: object) -> ExtractedEntity:
    values: dict[str, object] = {
        "text": "x" * length,
        "nlp_entity_type": "ORG",
        "char_start": start,
        "char_end": start + length,
        "page_number": 1,
        "sentence_number": 1,
        "nlp_confidence": NlpConfidence.LOW,
    }
    return ExtractedEntity.model_validate({**values, **overrides})


def count_rows(source: Engine | Connection, table: str, where: str = "true") -> int:
    """Rows of a table as a fresh connection sees them (committed data only for an engine)."""
    statement = text(f"select count(*) from {table} where {where}")
    if isinstance(source, Connection):
        return int(source.execute(statement).scalar_one())
    with source.connect() as connection:
        return int(connection.execute(statement).scalar_one())


def give_up_on_locks_quickly(connection: Connection, milliseconds: int = 150) -> None:
    """Make this transaction fail instead of waiting when another one holds a row it needs."""
    connection.execute(text(f"set local lock_timeout = '{milliseconds}ms'"))


def wait_until_blocked(engine: Engine, timeout: float = 10.0) -> None:
    """Return once some other session is waiting for a lock; polls the server, never sleeps."""
    waiting = text("select count(*) from pg_stat_activity where wait_event_type = 'Lock'")
    deadline = time.monotonic() + timeout
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        while time.monotonic() < deadline:
            if connection.execute(waiting).scalar_one() > 0:
                return
    raise AssertionError(f"no session started waiting for a lock within {timeout}s")
