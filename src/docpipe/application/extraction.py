"""The extraction stage of one run: resumable part by part, safe to run twice."""

from collections.abc import Callable
from datetime import datetime
from uuid import UUID

from docpipe.application.stage_log import job_failed, log, ms_since
from docpipe.domain.config_models import Ruleset
from docpipe.domain.entities import DocumentPart
from docpipe.domain.enums import RunStatus, Stage
from docpipe.domain.errors import LeaseLost
from docpipe.domain.ports import Clock, Extractor, Splitter
from docpipe.domain.records import JobRecord
from docpipe.domain.repositories import UnitOfWork


class ExtractionPlan:
    """What a claimed extraction job still has to do."""

    def __init__(
        self, job: JobRecord, source_text: str, ruleset: Ruleset, started: datetime
    ) -> None:
        self.job = job
        self.source_text = source_text
        self.ruleset = ruleset
        self.started = started


class RunExtraction:
    def __init__(
        self,
        uow: UnitOfWork,
        splitter: Splitter,
        extractor_for: Callable[[Ruleset], Extractor],
        clock: Clock,
        lease_seconds: int,
        max_attempts: int,
    ) -> None:
        self._uow = uow
        self._splitter = splitter
        self._extractor_for = extractor_for
        self._clock = clock
        self._lease_seconds = lease_seconds
        self._max_attempts = max_attempts

    def execute(self, job_id: UUID, owner: str) -> None:
        """Run the job if it can be claimed. Stops quietly if the job is taken away."""
        plan = self._claim(job_id, owner)
        if plan is None:
            return
        try:
            self._extract_remaining_parts(plan, owner)
            tokens = self._finish(plan.job, owner)
        except LeaseLost:
            return
        log.info(
            "extraction finished",
            extra={
                "job_id": str(plan.job.id),
                "run_id": str(plan.job.run_id),
                "tokens": tokens,
                "ms": ms_since(self._clock, plan.started),
            },
        )

    def _claim(self, job_id: UUID, owner: str) -> ExtractionPlan | None:
        """Take the lease, or fail the job and its run once the attempts are used up."""
        with self._uow.begin() as tx:
            now = self._clock.now()
            job = tx.jobs.claim(job_id, owner, now, self._lease_seconds)
            if job is None:
                return None
            if job.attempts > self._max_attempts:
                tx.jobs.fail(job.id, now, f"gave up after {self._max_attempts} attempts")
                tx.runs.set_status(job.run_id, RunStatus.FAILED, now)
                job_failed(Stage.EXTRACTION, job, job.attempts, "attempts used up")
                return None
            run = tx.runs.get(job.run_id)
            tx.runs.set_status(run.id, RunStatus.EXTRACTING, now)
            ruleset = tx.config.ruleset(run.ruleset_version)
            plan = ExtractionPlan(job, tx.runs.source_text(run.id), ruleset, now)
        log.info(
            "extraction started",
            extra={
                "job_id": str(job.id),
                "run_id": str(job.run_id),
                "attempt": job.attempts,
                "resume_from": job.checkpoint or 0,
            },
        )
        return plan

    def _extract_remaining_parts(self, plan: ExtractionPlan, owner: str) -> None:
        extractor = self._extractor_for(plan.ruleset)
        done_up_to = plan.job.checkpoint or 0
        for part in self._splitter.split(plan.source_text):
            if part.base_offset >= done_up_to:
                self._extract_part(plan.job, owner, part, extractor)

    def _extract_part(
        self, job: JobRecord, owner: str, part: DocumentPart, extractor: Extractor
    ) -> None:
        """One part, one transaction: its tokens and the checkpoint commit together."""
        entities = extractor.extract(part)
        with self._uow.begin() as tx:
            now = self._clock.now()
            tx.jobs.assert_owned(job.id, owner, now)
            tx.tokens.insert_extracted(job.run_id, entities)
            tx.jobs.set_checkpoint(job.id, part.base_offset + len(part.text))
            tx.jobs.heartbeat(job.id, owner, now, self._lease_seconds)

    def _finish(self, job: JobRecord, owner: str) -> int:
        """Fix the total, close this job and queue classification, atomically. The total."""
        with self._uow.begin() as tx:
            now = self._clock.now()
            tx.jobs.assert_owned(job.id, owner, now)
            total = tx.tokens.count(job.run_id)
            tx.runs.set_total_tokens(job.run_id, total)
            tx.jobs.succeed(job.id, now)
            tx.jobs.create(job.run_id, Stage.CLASSIFICATION, now)
            tx.runs.set_status(job.run_id, RunStatus.CLASSIFYING, now)
        return total
