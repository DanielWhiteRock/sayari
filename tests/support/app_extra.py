"""An in-memory unit of work that follows the rules of the SQL repositories, for unit tests."""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from docpipe.domain import enums as en
from docpipe.domain import records as rec
from docpipe.domain.entities import ExtractedEntity, TokenClassification
from docpipe.domain.errors import LeaseLost
from docpipe.domain.tiers import start_tier
from tests.support.app_config import MemoryConfig
from tests.support.app_requests import MemoryRequests
from tests.support.app_state import (
    JOB,
    PENDING,
    REQUEUED,
    RUN,
    Repository,
    State,
    put,
)


class MemoryDocuments(Repository):
    def create(self, document_id: str, now: datetime) -> None:
        new = rec.DocumentRecord(id=document_id, current_run_id=None, created_at=now)
        self._s.documents.setdefault(document_id, new)

    def get(self, document_id: str) -> rec.DocumentRecord | None:
        return self._s.documents.get(document_id)

    lock = get

    def set_current_run(self, document_id: str, run_id: UUID) -> None:
        put(self._s.documents, document_id, current_run_id=run_id)


class MemoryRuns(Repository):
    def create(self, new: rec.NewRun) -> rec.RunRecord:
        values = new.model_dump(exclude={"source_text"}) | {"id": uuid4(), "status": "pending"}
        blank = {"total_tokens": None, "processed_count": 0, "failed_count": 0}
        run = rec.RunRecord.model_validate(values | blank | {"completed_at": None})
        self._s.runs[run.id], self._s.texts[run.id] = run, new.source_text
        return run

    def get(self, run_id: UUID) -> rec.RunRecord:
        return self._s.runs[run_id]

    def source_text(self, run_id: UUID) -> str:
        return self._s.texts[run_id]

    def current(self, limit: int, offset: int) -> tuple[list[rec.RunRecord], int]:
        ids = [doc.current_run_id for doc in self._s.documents.values() if doc.current_run_id]
        runs = sorted((self._s.runs[item] for item in ids), key=lambda run: run.document_id)
        runs.sort(key=lambda run: run.created_at, reverse=True)
        return runs[offset : offset + limit], len(runs)

    def set_status(self, run_id: UUID, status: en.RunStatus, now: datetime) -> None:
        finished = status in (RUN.COMPLETED, RUN.FAILED)
        stamp = {} if status is RUN.SUPERSEDED else {"completed_at": now if finished else None}
        put(self._s.runs, run_id, status=status, **stamp)

    def set_total_tokens(self, run_id: UUID, total: int) -> None:
        put(self._s.runs, run_id, total_tokens=total)

    def add_progress(self, run_id: UUID, processed: int, failed: int) -> None:
        run = self._s.runs[run_id]
        done, lost = run.processed_count + processed, run.failed_count + failed
        put(self._s.runs, run_id, processed_count=done, failed_count=lost)

    def subtract_failed(self, run_id: UUID, count: int) -> None:
        self.add_progress(run_id, -count, -count)


class MemoryJobs(Repository):
    def _claimable(self, job: rec.JobRecord, now: datetime) -> bool:
        expired = job.lease_expires_at is not None and job.lease_expires_at < now
        return job.status is JOB.PENDING or (job.status is JOB.RUNNING and expired)

    def create(self, run_id: UUID, stage: en.Stage, now: datetime) -> rec.JobRecord:
        empty = dict.fromkeys(rec.JobRecord.model_fields)
        values = {"id": uuid4(), "run_id": run_id, "stage": stage, "created_at": now}
        job = rec.JobRecord.model_validate(empty | values | {"status": "pending", "attempts": 0})
        self._s.jobs[job.id] = job
        return job

    def get(self, job_id: UUID) -> rec.JobRecord:
        return self._s.jobs[job_id]

    def for_run(self, run_id: UUID) -> list[rec.JobRecord]:
        found = [job for job in self._s.jobs.values() if job.run_id == run_id]
        return sorted(found, key=lambda job: job.created_at)

    lock_for_run = for_run

    def claimable(self, stage: en.Stage, now: datetime, limit: int) -> list[rec.JobRecord]:
        found = [j for j in self._s.jobs.values() if j.stage is stage and self._claimable(j, now)]
        return sorted(found, key=lambda job: job.created_at)[:limit]

    def claim(
        self, job_id: UUID, owner: str, now: datetime, lease_seconds: int
    ) -> rec.JobRecord | None:
        job = self._s.jobs.get(job_id)
        if job is None or not self._claimable(job, now):
            return None
        lease = now + timedelta(seconds=lease_seconds)
        put(self._s.jobs, job_id, status=JOB.RUNNING, lease_owner=owner)
        put(self._s.jobs, job_id, attempts=job.attempts + 1, lease_expires_at=lease)
        return put(self._s.jobs, job_id, started_at=job.started_at or now)

    def heartbeat(self, job_id: UUID, owner: str, now: datetime, lease_seconds: int) -> bool:
        job = self._s.jobs[job_id]
        if job.lease_owner != owner or job.status is not JOB.RUNNING:
            return False
        put(self._s.jobs, job_id, lease_expires_at=now + timedelta(seconds=lease_seconds))
        return True

    def assert_owned(self, job_id: UUID, owner: str, now: datetime) -> None:
        job = self._s.jobs[job_id]
        expired = job.lease_expires_at is None or job.lease_expires_at < now
        if job.status is not JOB.RUNNING or job.lease_owner != owner or expired:
            raise LeaseLost(f"job {job_id} is no longer owned by {owner}")

    def set_checkpoint(self, job_id: UUID, offset: int) -> None:
        put(self._s.jobs, job_id, checkpoint=offset)

    def succeed(self, job_id: UUID, now: datetime) -> None:
        self._finish(job_id, JOB.SUCCEEDED, now, None)

    def fail(self, job_id: UUID, now: datetime, error: str) -> None:
        self._finish(job_id, JOB.FAILED, now, error)

    def _finish(self, job_id: UUID, status: en.JobStatus, now: datetime, error: str | None) -> None:
        put(self._s.jobs, job_id, status=status, ended_at=now, last_error=error)
        put(self._s.jobs, job_id, lease_owner=None, lease_expires_at=None)

    def cancel_unfinished(self, run_id: UUID, now: datetime) -> None:
        for job in self.for_run(run_id):
            if job.status in (JOB.PENDING, JOB.RUNNING):
                put(self._s.jobs, job.id, status=JOB.CANCELLED, ended_at=now, lease_owner=None)

    def reset_failed(self, run_id: UUID) -> int:
        failed = [job for job in self.for_run(run_id) if job.status is JOB.FAILED]
        for job in failed:
            put(self._s.jobs, job.id, status=JOB.PENDING, attempts=0, **REQUEUED)
        return len(failed)

    def reopen(self, run_id: UUID, stage: en.Stage) -> bool:
        done = [j for j in self.for_run(run_id) if (j.stage, j.status) == (stage, JOB.SUCCEEDED)]
        for job in done:
            put(self._s.jobs, job.id, status=JOB.PENDING, attempts=0, **REQUEUED)
        return len(done) == 1


class MemoryTokens(Repository):
    def _of_run(self, run_id: UUID, pending_only: bool = False) -> list[rec.TokenRecord]:
        found = [token for token in self._s.tokens.values() if token.run_id == run_id]
        found = [token for token in found if token.status is PENDING or not pending_only]
        return sorted(found, key=lambda token: token.char_start)

    def _finish_pending(self, token_id: UUID, **changes: object) -> bool:
        token = self._s.tokens.get(token_id)
        if token is None or token.status is not PENDING:
            return False
        put(self._s.tokens, token_id, **changes)
        return True

    def insert_extracted(self, run_id: UUID, entities: Sequence[ExtractedEntity]) -> int:
        taken = {(token.char_start, token.char_end) for token in self._of_run(run_id)}
        blank = dict.fromkeys(rec.TokenRecord.model_fields) | {"run_id": run_id, "status": PENDING}
        before = len(taken)
        for entity in entities:
            if (entity.char_start, entity.char_end) not in taken:
                taken.add((entity.char_start, entity.char_end))
                values = {"id": uuid4(), "tier": start_tier(entity.nlp_confidence)}
                token = rec.TokenRecord.model_validate(blank | entity.model_dump() | values)
                self._s.tokens[token.id] = token
        return len(taken) - before

    def count(self, run_id: UUID) -> int:
        return len(self._of_run(run_id))

    def pending_tiers(self, run_id: UUID) -> list[int]:
        return sorted({token.tier for token in self._of_run(run_id, pending_only=True)})

    def next_pending(self, run_id: UUID, tier: int, limit: int) -> list[rec.TokenRecord]:
        pending = self._of_run(run_id, pending_only=True)
        return [token for token in pending if token.tier == tier][:limit]

    def classify(
        self, token_id: UUID, result: TokenClassification, tier: int, llm_call_id: UUID | None,
        now: datetime,
    ) -> bool:  # fmt: skip
        answer = result.model_dump(exclude={"token_id"})
        stamp = {"tier": tier, "llm_call_id": llm_call_id, "classified_at": now}
        return self._finish_pending(token_id, status=en.TokenStatus.CLASSIFIED, **answer, **stamp)

    def escalate(self, token_id: UUID, next_tier: int) -> bool:
        return self._finish_pending(token_id, tier=next_tier)

    def needs_review(
        self,
        token_id: UUID,
        best: TokenClassification | None,
        llm_call_id: UUID | None,
        now: datetime,
    ) -> bool:
        flagged: dict[str, object] = {"status": en.TokenStatus.NEEDS_REVIEW}
        flagged["classification"] = best.classification if best else en.Category.UNKNOWN
        if best is not None:
            flagged.update(confidence=best.confidence, reasoning=best.reasoning)
        return self._finish_pending(token_id, llm_call_id=llm_call_id, classified_at=now, **flagged)

    def fail(self, token_ids: Sequence[UUID]) -> int:
        return sum(self._finish_pending(item, status=en.TokenStatus.FAILED) for item in token_ids)

    def reset_failed(self, run_id: UUID) -> int:
        failed = [t for t in self._of_run(run_id) if t.status is en.TokenStatus.FAILED]
        for token in failed:
            put(self._s.tokens, token.id, status=PENDING)
        return len(failed)

    def delete_for_run(self, run_id: UUID) -> None:
        jobs = {job.id for job in self._s.jobs.values() if job.run_id == run_id}
        for token in self._of_run(run_id):
            del self._s.tokens[token.id]
        for call_id in [key for key, item in self._s.calls.items() if item.call.job_id in jobs]:
            del self._s.calls[call_id]

    def get(self, token_id: UUID) -> rec.TokenRecord | None:
        return self._s.tokens.get(token_id)

    def query(self, flt: rec.TokenFilter) -> rec.TokenPage:
        wanted = flt.model_dump(exclude={"limit", "offset", "document_id", "page"})
        wanted["page_number"] = flt.page
        views: list[rec.TokenView] = []
        for document in self._s.documents.values():
            if document.current_run_id is None or flt.document_id not in (None, document.id):
                continue
            for token in self._of_run(document.current_run_id):
                if all(v is None or getattr(token, k) == v for k, v in wanted.items()):
                    views.append(rec.TokenView(document_id=document.id, **token.model_dump()))
        page = views[flt.offset : flt.offset + flt.limit]
        return rec.TokenPage(total=len(views), limit=flt.limit, offset=flt.offset, items=page)


class MemoryLlmCalls(Repository):
    def record(
        self, call: rec.NewLlmCall, request: dict[str, object], response: dict[str, object]
    ) -> UUID:
        stored = rec.LlmCallRecord(id=uuid4(), **call.model_dump())
        trace = rec.LlmCallWithTrace(call=stored, request=request, response=response)
        self._s.calls[stored.id] = trace
        return stored.id

    def for_token(self, token_id: UUID) -> list[rec.LlmCallWithTrace]:
        token = self._s.tokens[token_id]
        jobs = {job.id for job in self._s.jobs.values() if job.run_id == token.run_id}
        calls = [item for item in self._s.calls.values() if item.call.job_id in jobs]
        named = [c for c in calls if str(token_id) in json.dumps(c.request)]
        found = [c for c in calls if c in named or c.call.id == token.llm_call_id]
        return sorted(found, key=lambda item: item.call.created_at)


class MemoryTransaction:
    def __init__(self, state: State) -> None:
        self.documents = MemoryDocuments(state)
        self.runs = MemoryRuns(state)
        self.jobs = MemoryJobs(state)
        self.requests = MemoryRequests(state)
        self.tokens = MemoryTokens(state)
        self.llm_calls = MemoryLlmCalls(state)
        self.config = MemoryConfig(state)


class MemoryUnitOfWork:
    def __init__(self) -> None:
        self.state = State()

    @contextmanager
    def begin(self) -> Iterator[MemoryTransaction]:
        saved = {name: dict(rows) for name, rows in vars(self.state).items()}
        try:
            yield MemoryTransaction(self.state)
        except BaseException:
            vars(self.state).update(saved)
            raise
