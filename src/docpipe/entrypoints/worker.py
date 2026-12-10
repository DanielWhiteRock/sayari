"""Command: run one stage of one document, then exit.

    python -m docpipe.entrypoints.worker extract|classify --job-id <uuid>

Exit code 0 when the job is done or there was nothing to do, 1 on failure.
"""

import argparse
import os
import sys
import threading
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.exc import NoResultFound

from docpipe.application.job_failure import FailJob
from docpipe.domain.enums import Stage
from docpipe.domain.records import JobRecord
from docpipe.entrypoints.heartbeat import Heartbeat
from docpipe.entrypoints.wiring import (
    build_classification,
    build_classifier,
    build_extraction,
    owner_id,
)
from docpipe.infrastructure.db.engine import create_engine_from
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.logging import bind_context, configure_logging, error_fields, get_logger
from docpipe.infrastructure.settings import Settings
from docpipe.infrastructure.system import SystemClock

__all__ = ["Heartbeat", "main"]
STAGES = {"extract": Stage.EXTRACTION, "classify": Stage.CLASSIFICATION}


def find_job(uow: SqlUnitOfWork, job_id: UUID, stage: Stage) -> JobRecord | None:
    """The job, with its ids bound to the log context. None if it is not this stage's job."""
    with uow.begin() as tx:
        try:
            job = tx.jobs.get(job_id)
        except NoResultFound:
            return None
        run = tx.runs.get(job.run_id)
    bind_context(document_id=run.document_id, run_id=run.id)
    return job if job.stage is stage else None


def stop_now() -> None:
    """The job was cancelled or taken over: stop mid-flight. Nothing uncommitted survives."""
    get_logger().warning("lease lost, stopping")
    sys.stdout.flush()
    os._exit(0)


def execute(stage: Stage, job: JobRecord, settings: Settings, uow: SqlUnitOfWork) -> None:
    owner = owner_id()
    if stage is Stage.EXTRACTION:
        build_extraction(settings, uow).execute(job.id, owner)
        return
    try:
        classifier = build_classifier(settings)
    except ValueError as error:
        FailJob(uow, SystemClock(), settings.lease_seconds).execute(job.id, owner, str(error))
        raise
    build_classification(settings, uow, classifier).execute(job.id, owner)


def run(stage: Stage, job_id: UUID, settings: Settings) -> None:
    uow = SqlUnitOfWork(create_engine_from(settings))
    log = get_logger()
    job = find_job(uow, job_id, stage)
    if job is None:
        log.info("nothing to do")
        return
    done = threading.Event()
    beat = Heartbeat(
        uow, job.id, owner_id(), SystemClock(), settings.lease_seconds, settings.heartbeat_seconds
    )
    beat.start(done, stop_now)
    try:
        execute(stage, job, settings, uow)
    finally:
        done.set()
    with uow.begin() as tx:
        after = tx.jobs.get(job.id)
    log.info("job finished", status=after.status.value, attempts=after.attempts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="worker", description=__doc__)
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--job-id", type=UUID, required=True)
    args = parser.parse_args(argv)
    try:
        settings = Settings()
    except ValueError as error:
        configure_logging("worker")
        get_logger().critical("settings invalid", **error_fields(error))
        return 1
    configure_logging("worker", settings.log_dir)
    bind_context(job_id=args.job_id, stage=STAGES[args.stage].value)
    try:
        run(STAGES[args.stage], args.job_id, settings)
    except Exception as error:
        get_logger().error("job crashed", **error_fields(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
