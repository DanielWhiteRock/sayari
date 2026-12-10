"""Submitting a document: first run, same text, retry of failures, or full rerun."""

import hashlib
from enum import StrEnum

from docpipe.domain.base import Frozen
from docpipe.domain.enums import JobStatus, RunStatus, Stage
from docpipe.domain.ports import Clock
from docpipe.domain.records import NewRequest, NewRun, RequestOrigin, RunRecord
from docpipe.domain.repositories import Transaction, UnitOfWork


class SubmitAction(StrEnum):
    CREATE = "create"
    RETURN = "return"
    RETRY = "retry"
    RERUN = "rerun"


class SubmitResult(Frozen):
    run: RunRecord
    action: SubmitAction


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decide_submission(
    current: RunRecord | None, has_failed_job: bool, text_sha256: str, force: bool
) -> SubmitAction:
    """What a submission means, given the document's current run."""
    if current is None:
        return SubmitAction.CREATE
    if force or current.text_sha256 != text_sha256:
        return SubmitAction.RERUN
    if has_failed_job or current.failed_count > 0 or current.status is RunStatus.FAILED:
        return SubmitAction.RETRY
    return SubmitAction.RETURN


class SubmitDocument:
    def __init__(self, uow: UnitOfWork, clock: Clock) -> None:
        self._uow = uow
        self._clock = clock

    def execute(
        self,
        document_id: str,
        text: str,
        force: bool = False,
        origin: RequestOrigin | None = None,
    ) -> SubmitResult:
        """One transaction, serialised per document by a row lock.

        With an origin, the request is recorded against the run it got, in the same
        transaction: a request has a row exactly when its submission committed.
        """
        digest = text_sha256(text)
        with self._uow.begin() as tx:
            current, failed_job = self._lock_current_run(tx, document_id)
            action = decide_submission(current, failed_job, digest, force)
            run = self._apply(tx, action, current, document_id, text, digest)
            if origin is not None:
                tx.requests.add(
                    NewRequest(
                        id=origin.request_id,
                        document_id=document_id,
                        run_id=run.id,
                        file_name=origin.file_name,
                        source=origin.source,
                        received_at=self._clock.now(),
                    )
                )
            return SubmitResult(run=run, action=action)

    def _lock_current_run(self, tx: Transaction, document_id: str) -> tuple[RunRecord | None, bool]:
        """The document's current run and whether one of its jobs failed.

        Locks the document, then the run's jobs, and only then reads the run: the workers'
        order is job, tokens, run, so a worker either commits before this submission sees
        the run or waits until it is done. Neither can deadlock or miss the other's work.
        """
        tx.documents.create(document_id, self._clock.now())
        document = tx.documents.lock(document_id)
        if document is None or document.current_run_id is None:
            return None, False
        jobs = tx.jobs.lock_for_run(document.current_run_id)
        failed_job = any(job.status is JobStatus.FAILED for job in jobs)
        return tx.runs.get(document.current_run_id), failed_job

    def _apply(
        self,
        tx: Transaction,
        action: SubmitAction,
        current: RunRecord | None,
        document_id: str,
        text: str,
        digest: str,
    ) -> RunRecord:
        if current is None:
            return self._create_run(tx, document_id, text, digest, run_number=1)
        if action is SubmitAction.RERUN:
            self._discard(tx, current)
            return self._create_run(tx, document_id, text, digest, current.run_number + 1)
        if action is SubmitAction.RETRY:
            return self._retry(tx, current)
        return current

    def _create_run(
        self, tx: Transaction, document_id: str, text: str, digest: str, run_number: int
    ) -> RunRecord:
        now = self._clock.now()
        run = tx.runs.create(
            NewRun(
                document_id=document_id,
                run_number=run_number,
                source_text=text,
                text_sha256=digest,
                size_bytes=len(text.encode("utf-8")),
                ruleset_version=tx.config.active_ruleset().version,
                ladder_version=tx.config.active_ladder().version,
                created_at=now,
            )
        )
        tx.documents.set_current_run(document_id, run.id)
        tx.jobs.create(run.id, Stage.EXTRACTION, now)
        return run

    def _discard(self, tx: Transaction, run: RunRecord) -> None:
        """Supersede a run: stop its jobs and delete its tokens, calls and traces."""
        now = self._clock.now()
        tx.runs.set_status(run.id, RunStatus.SUPERSEDED, now)
        tx.jobs.cancel_unfinished(run.id, now)
        tx.tokens.delete_for_run(run.id)

    def _retry(self, tx: Transaction, run: RunRecord) -> RunRecord:
        """Requeue only what failed; finished tokens are not touched."""
        reset_tokens = tx.tokens.reset_failed(run.id)
        tx.runs.subtract_failed(run.id, reset_tokens)
        tx.jobs.reset_failed(run.id)
        if reset_tokens:
            tx.jobs.reopen(run.id, Stage.CLASSIFICATION)
        stages = {job.stage: job.status for job in tx.jobs.for_run(run.id)}
        extracted = stages.get(Stage.EXTRACTION) is JobStatus.SUCCEEDED
        status = RunStatus.CLASSIFYING if extracted else RunStatus.PENDING
        tx.runs.set_status(run.id, status, self._clock.now())
        return tx.runs.get(run.id)
