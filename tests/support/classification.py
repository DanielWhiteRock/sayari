"""Helpers for classification tests: a prepared run and scriptable classifiers."""

from collections.abc import Callable
from uuid import UUID

from sqlalchemy import text

from docpipe.application.classification import RunClassification
from docpipe.application.context import OffsetContextBuilder
from docpipe.application.extraction import RunExtraction
from docpipe.application.splitting import BoundarySplitter
from docpipe.application.submission import SubmitDocument
from docpipe.domain.config_models import NewTier
from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    LlmUsage,
    TokenClassification,
)
from docpipe.domain.enums import Category, ContextScope, Stage
from docpipe.domain.ports import Classifier, Extractor
from docpipe.domain.records import JobRecord, RunRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.nlp.stub_extractor import StubExtractor
from tests.support.fakes import FakeClock, RecordingSleeper

LEASE, MAX_ATTEMPTS, RETRY_BUDGET = 15, 3, 3
Behaviour = Callable[[ClassificationRequest], ClassificationResponse]


class Boom(RuntimeError):
    pass


def respond(
    request: ClassificationRequest,
    confidence: float = 0.95,
    category: Category = Category.PERSON,
) -> ClassificationResponse:
    """A well-formed answer for every token in the request."""
    results = [
        TokenClassification(
            token_id=item.token_id, classification=category, confidence=confidence, reasoning="r"
        )
        for item in request.tokens
    ]
    return ClassificationResponse(
        results=results,
        usage=LlmUsage(input_tokens=100, output_tokens=20, latency_ms=30),
        raw_request={"model": request.model, "token_ids": [str(r.token_id) for r in results]},
        raw_response={"n": len(results)},
    )


class SpyClassifier:
    """Records every request and answers through a replaceable behaviour."""

    def __init__(self, behaviour: Behaviour = respond) -> None:
        self.behaviour = behaviour
        self.requests: list[ClassificationRequest] = []

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        self.requests.append(request)
        return self.behaviour(request)

    @property
    def requested_token_ids(self) -> set[UUID]:
        return {item.token_id for request in self.requests for item in request.tokens}


def exploding_after(calls: int) -> SpyClassifier:
    """Answers normally, then dies like a killed worker on the next call."""
    spy = SpyClassifier()

    def behaviour(request: ClassificationRequest) -> ClassificationResponse:
        if len(spy.requests) > calls:
            raise Boom
        return respond(request)

    spy.behaviour = behaviour
    return spy


def use_ladder(
    uow: SqlUnitOfWork, batch_size: int = 10, thresholds: tuple[float, ...] = (0.8, 0.8, 0.7)
) -> None:
    """Activate a ladder with the given batch size and one LLM tier per threshold."""
    scopes = [ContextScope.SENTENCE, ContextScope.PARAGRAPH, ContextScope.SECTION]
    with uow.begin() as tx:
        prompt_id = tx.config.active_prompt("classify_v1").id
        tiers = [
            NewTier(level=0, model=None, prompt_id=None, context_scope=ContextScope.NONE,
                    accept_threshold=1.0, batch_size=50)
        ]  # fmt: skip
        for level, threshold in enumerate(thresholds, start=1):
            tiers.append(
                NewTier(level=level, model=f"model-{level}", prompt_id=prompt_id,
                        context_scope=scopes[level - 1], accept_threshold=threshold,
                        batch_size=batch_size)
            )  # fmt: skip
        tx.config.activate_ladder(tx.config.create_ladder_draft(tiers, "test").version)


def prepare(
    uow: SqlUnitOfWork,
    clock: FakeClock,
    body: str,
    extractor: Extractor | None = None,
    document_id: str = "doc-1",
) -> tuple[RunRecord, JobRecord]:
    """Submit a document and run extraction, leaving a pending classification job."""
    run = SubmitDocument(uow, clock).execute(document_id, body).run
    with uow.begin() as tx:
        job = tx.jobs.for_run(run.id)[0]
    chosen = extractor or StubExtractor()
    RunExtraction(
        uow, BoundarySplitter(100_000), lambda _: chosen, clock, LEASE, MAX_ATTEMPTS
    ).execute(job.id, "extractor")
    with uow.begin() as tx:
        jobs = {item.stage: item for item in tx.jobs.for_run(run.id)}
        return tx.runs.get(run.id), jobs[Stage.CLASSIFICATION]


def classify_with(
    uow: SqlUnitOfWork,
    classifier: Classifier,
    clock: FakeClock,
    sleeper: RecordingSleeper | None = None,
) -> RunClassification:
    return RunClassification(
        uow=uow,
        classifier=classifier,
        provider="spy",
        context=OffsetContextBuilder(max_sentence_chars=500),
        clock=clock,
        sleeper=sleeper or RecordingSleeper(),
        lease_seconds=LEASE,
        max_attempts=MAX_ATTEMPTS,
        retry_budget=RETRY_BUDGET,
    )


def rows(uow: SqlUnitOfWork, sql: str, **params: object) -> list[tuple[object, ...]]:
    with uow.begin() as tx:
        return [tuple(row) for row in tx.connection.execute(text(sql), params)]


def run_of(uow: SqlUnitOfWork, run_id: UUID) -> RunRecord:
    with uow.begin() as tx:
        return tx.runs.get(run_id)


def job_of(uow: SqlUnitOfWork, job_id: UUID) -> JobRecord:
    with uow.begin() as tx:
        return tx.jobs.get(job_id)


def numbered_text(count: int) -> str:
    """A document whose stub extraction yields exactly `count` number tokens."""
    return " ".join(f"item {number}." for number in range(100, 100 + count))
