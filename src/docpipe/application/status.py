"""A document's manifest as a client sees it: progress, stage states and durations."""

from datetime import datetime
from uuid import UUID

from docpipe.domain.base import Frozen
from docpipe.domain.enums import JobStatus, RunStatus, Stage
from docpipe.domain.errors import DocumentNotFound
from docpipe.domain.records import JobRecord
from docpipe.domain.repositories import Transaction, UnitOfWork


class StageStatus(Frozen):
    status: JobStatus
    attempts: int
    started_at: datetime | None
    ended_at: datetime | None
    duration_seconds: float | None
    last_error: str | None


class DocumentStatus(Frozen):
    document_id: str
    run_id: UUID
    run_number: int
    status: RunStatus
    size_bytes: int
    processed_count: int
    total_tokens: int | None
    failed_count: int
    extraction: StageStatus | None
    classification: StageStatus | None


def stage_status(job: JobRecord | None) -> StageStatus | None:
    """A stage's state. The duration exists once the stage has both started and ended."""
    if job is None:
        return None
    finished = job.started_at is not None and job.ended_at is not None
    return StageStatus(
        status=job.status,
        attempts=job.attempts,
        started_at=job.started_at,
        ended_at=job.ended_at,
        duration_seconds=(job.ended_at - job.started_at).total_seconds() if finished else None,  # type: ignore[operator]
        last_error=job.last_error,
    )


def current_run_id(tx: Transaction, document_id: str) -> UUID:
    document = tx.documents.get(document_id)
    if document is None or document.current_run_id is None:
        raise DocumentNotFound(f"document {document_id!r} does not exist")
    return document.current_run_id


class GetStatus:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, document_id: str) -> DocumentStatus:
        """The current run of the document. Raises DocumentNotFound."""
        with self._uow.begin() as tx:
            run = tx.runs.get(current_run_id(tx, document_id))
            jobs = {job.stage: job for job in tx.jobs.for_run(run.id)}
        return DocumentStatus(
            document_id=run.document_id,
            run_id=run.id,
            run_number=run.run_number,
            status=run.status,
            size_bytes=run.size_bytes,
            processed_count=run.processed_count,
            total_tokens=run.total_tokens,
            failed_count=run.failed_count,
            extraction=stage_status(jobs.get(Stage.EXTRACTION)),
            classification=stage_status(jobs.get(Stage.CLASSIFICATION)),
        )
