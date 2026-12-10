"""The classification stage of one run: tier by tier, batch by batch, resumable."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from docpipe.application.classification_batch import build_request, call_row, rule_label, trace_of
from docpipe.application.llm_retry import CallResult, call_with_budget
from docpipe.application.stage_log import job_failed, log, ms_since
from docpipe.application.tiers import TokenOutcome, decide_token_outcome
from docpipe.domain.config_models import Ladder, Tier
from docpipe.domain.entities import ClassificationRequest
from docpipe.domain.enums import RunStatus, Stage
from docpipe.domain.errors import LeaseLost
from docpipe.domain.ports import Classifier, Clock, ContextBuilder, Sleeper
from docpipe.domain.records import JobRecord, TokenRecord
from docpipe.domain.repositories import Transaction, UnitOfWork

AUTH_FAILED = "LLM authentication failed: check ANTHROPIC_API_KEY"
DEFAULT_BATCH = 50


@dataclass(frozen=True)
class Work:
    """A claimed classification job and what it needs for the whole run."""

    job: JobRecord
    owner: str
    source_text: str
    ladder: Ladder
    started: datetime

    @property
    def run_id(self) -> UUID:
        return self.job.run_id


class RunClassification:
    def __init__(
        self,
        uow: UnitOfWork,
        classifier: Classifier,
        provider: str,
        context: ContextBuilder,
        clock: Clock,
        sleeper: Sleeper,
        lease_seconds: int,
        max_attempts: int,
        retry_budget: int,
    ) -> None:
        self._uow = uow
        self._classifier = classifier
        self._provider = provider
        self._context = context
        self._clock = clock
        self._sleeper = sleeper
        self._lease_seconds = lease_seconds
        self._max_attempts = max_attempts
        self._retry_budget = retry_budget

    def execute(self, job_id: UUID, owner: str) -> None:
        """Run the job if it can be claimed. Stops quietly if the job is taken away."""
        work = self._claim(job_id, owner)
        if work is None:
            return
        try:
            while self._work_one_batch(work):
                pass
        except LeaseLost:
            return

    def _claim(self, job_id: UUID, owner: str) -> Work | None:
        """Take the lease, or fail the job and its run once the attempts are used up."""
        with self._uow.begin() as tx:
            now = self._clock.now()
            job = tx.jobs.claim(job_id, owner, now, self._lease_seconds)
            if job is None:
                return None
            if job.attempts > self._max_attempts:
                tx.jobs.fail(job.id, now, f"gave up after {self._max_attempts} attempts")
                tx.runs.set_status(job.run_id, RunStatus.FAILED, now)
                job_failed(Stage.CLASSIFICATION, job, job.attempts, "attempts used up")
                return None
            run = tx.runs.get(job.run_id)
            ladder = tx.config.ladder(run.ladder_version)
            work = Work(job, owner, tx.runs.source_text(run.id), ladder, now)
        log.info(
            "classification started",
            extra={"job_id": str(job.id), "run_id": str(job.run_id), "attempt": job.attempts},
        )
        return work

    def _work_one_batch(self, work: Work) -> bool:
        """Do the next batch of the lowest pending tier. False when the job is over."""
        with self._uow.begin() as tx:
            tiers = tx.tokens.pending_tiers(work.run_id)
            level = tiers[0] if tiers else None
            tier = work.ladder.tier(level) if level is not None else None
            size = tier.batch_size if tier else DEFAULT_BATCH
            tokens = tx.tokens.next_pending(work.run_id, level, size) if level is not None else []
        if level is None:
            return not self._finish(work)
        if tier is None or (tier.level > 0 and (tier.model is None or tier.prompt_id is None)):
            self._give_up(work, tokens)
        elif tier.level == 0:
            self._label_by_rule(work, tokens)
        else:
            return self._ask_llm(work, tier, tokens)
        return True

    def _label_by_rule(self, work: Work, tokens: Sequence[TokenRecord]) -> None:
        with self._uow.begin() as tx:
            now = self._own(tx, work)
            done = sum(
                tx.tokens.classify(item.id, rule_label(item), 0, None, now) for item in tokens
            )
            tx.runs.add_progress(work.run_id, done, 0)

    def _give_up(self, work: Work, tokens: Sequence[TokenRecord]) -> None:
        """Tokens on a tier the ladder does not have go straight to a person."""
        with self._uow.begin() as tx:
            now = self._own(tx, work)
            done = sum(tx.tokens.needs_review(item.id, None, None, now) for item in tokens)
            tx.runs.add_progress(work.run_id, done, 0)

    def _ask_llm(self, work: Work, tier: Tier, tokens: Sequence[TokenRecord]) -> bool:
        """Call the model, store the call, then store what it decided. False if fatal."""
        assert tier.model is not None and tier.prompt_id is not None
        with self._uow.begin() as tx:
            template = tx.config.prompt(tier.prompt_id).template
        request = build_request(tokens, tier, tier.model, template, work.source_text, self._context)
        started = self._clock.now()
        result = call_with_budget(self._classifier, request, self._retry_budget, self._sleeper)
        call_id = self._record_calls(work, tier, request, result)
        if result.fatal is not None:
            self._fail(work, AUTH_FAILED)
            job_failed(Stage.CLASSIFICATION, work.job, work.job.attempts, "llm authentication")
            return False
        outcomes = self._apply_results(work, tier, tokens, result, call_id)
        fields = {
            "job_id": str(work.job.id),
            "run_id": str(work.run_id),
            "tier": tier.level,
            "model": tier.model,
            "tokens": len(tokens),
            "calls": len(result.attempts),
            "ms": ms_since(self._clock, started),
            **outcomes,
        }
        if result.exhausted:
            log.critical("llm retries used up", extra=fields)
        log.info("classification batch", extra=fields)
        return True

    def _record_calls(
        self, work: Work, tier: Tier, request: ClassificationRequest, result: CallResult
    ) -> UUID | None:
        """Every try becomes a call row with its trace, committed before any token changes."""
        assert tier.prompt_id is not None
        call_id = None
        with self._uow.begin() as tx:
            now = self._own(tx, work)
            for attempt in result.attempts:
                row = call_row(
                    attempt, work.job.id, tier.level, self._provider, request.model,
                    tier.prompt_id, now,
                )  # fmt: skip
                call_id = tx.llm_calls.record(row, *trace_of(attempt, request))
        return call_id

    def _apply_results(
        self,
        work: Work,
        tier: Tier,
        tokens: Sequence[TokenRecord],
        result: CallResult,
        call_id: UUID | None,
    ) -> dict[str, int]:
        """One transaction: each token is classified, moved up a tier, flagged or failed.

        Returns how many tokens went each way, for the log.
        """
        counts = {"classified": 0, "escalated": 0, "review": 0, "failed": 0}
        with self._uow.begin() as tx:
            now = self._own(tx, work)
            if result.exhausted:
                failed = tx.tokens.fail([item.id for item in tokens])
                tx.runs.add_progress(work.run_id, failed, failed)
                return counts | {"failed": failed}
            results = result.response.results if result.response else []
            answers = {item.token_id: item for item in results}
            done = 0
            for token in tokens:
                answer = answers.get(token.id)
                outcome = decide_token_outcome(answer, tier.level, work.ladder)
                if outcome is TokenOutcome.CLASSIFIED and answer is not None:
                    added = int(tx.tokens.classify(token.id, answer, tier.level, call_id, now))
                    counts["classified"] += added
                elif outcome is TokenOutcome.ESCALATE:
                    tx.tokens.escalate(token.id, tier.level + 1)
                    counts["escalated"] += 1
                    added = 0
                else:
                    added = int(tx.tokens.needs_review(token.id, answer, call_id, now))
                    counts["review"] += added
                done += added
            tx.runs.add_progress(work.run_id, done, 0)
        return counts

    def _finish(self, work: Work) -> bool:
        """Close the job and complete the run, unless new pending tokens appeared."""
        with self._uow.begin() as tx:
            now = self._own(tx, work)
            if tx.tokens.pending_tiers(work.run_id):
                return False
            tx.jobs.succeed(work.job.id, now)
            tx.runs.set_status(work.run_id, RunStatus.COMPLETED, now)
        log.info(
            "classification finished",
            extra={
                "job_id": str(work.job.id),
                "run_id": str(work.run_id),
                "ms": ms_since(self._clock, work.started),
            },
        )
        return True

    def _fail(self, work: Work, reason: str) -> None:
        with self._uow.begin() as tx:
            now = self._own(tx, work)
            tx.jobs.fail(work.job.id, now, reason)
            tx.runs.set_status(work.run_id, RunStatus.FAILED, now)

    def _own(self, tx: Transaction, work: Work) -> datetime:
        """Check the lease, extend it, and return the time. Raises LeaseLost if not ours."""
        now = self._clock.now()
        tx.jobs.assert_owned(work.job.id, work.owner, now)
        tx.jobs.heartbeat(work.job.id, work.owner, now, self._lease_seconds)
        return now
