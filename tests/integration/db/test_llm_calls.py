"""LLM calls and their traces: what is kept for each call and which calls a token shows."""

from uuid import UUID

import pytest

from docpipe.domain.entities import TokenClassification
from docpipe.domain.enums import Category, LlmOutcome
from docpipe.domain.records import NewLlmCall
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_job, add_token
from tests.support.db_extra import later, submit


class Batch:
    """A classification job of one document, recording calls against it."""

    def __init__(self, uow: SqlUnitOfWork, document_id: str = "doc-1") -> None:
        self.uow = uow
        self.run_id = submit(uow, document_id).id
        with uow.begin() as tx:
            self.job_id = add_job(tx.connection, self.run_id, "classification", status="running")
            self.prompt_id = tx.config.active_prompt("classify_v1").id

    def token(self, start: int = 0) -> UUID:
        with self.uow.begin() as tx:
            return add_token(tx.connection, self.run_id, start, start + 5)

    def call(self, *token_ids: UUID, seconds: float = 0, **overrides: object) -> UUID:
        values: dict[str, object] = {
            "job_id": self.job_id, "tier": 1, "provider": "stub", "model": "small",
            "prompt_id": self.prompt_id, "input_tokens": 11, "output_tokens": 7, "latency_ms": 30,
            "outcome": LlmOutcome.OK, "error": None, "created_at": later(seconds),
        }  # fmt: skip
        request: dict[str, object] = {"tokens": [{"token_id": str(item)} for item in token_ids]}
        new = NewLlmCall.model_validate({**values, **overrides})
        with self.uow.begin() as tx:
            return tx.llm_calls.record(new, request, {"results": []})

    def shown_for(self, token_id: UUID) -> list[UUID]:
        with self.uow.begin() as tx:
            return [item.call.id for item in tx.llm_calls.for_token(token_id)]


@pytest.fixture
def batch(seeded: SqlUnitOfWork) -> Batch:
    return Batch(seeded)


def test_a_failed_call_is_kept_with_its_outcome_and_error_text(batch: Batch) -> None:
    token_id = batch.token()
    batch.call(token_id, outcome=LlmOutcome.TIMEOUT, error="no answer after 30 s", tier=2,
               provider="anthropic", model="claude-haiku-5-5", output_tokens=0)  # fmt: skip
    with batch.uow.begin() as tx:
        (found,) = tx.llm_calls.for_token(token_id)
    assert (found.call.outcome, found.call.error) == (LlmOutcome.TIMEOUT, "no answer after 30 s")
    assert (found.call.tier, found.call.provider, found.call.model) == (
        2,
        "anthropic",
        "claude-haiku-5-5",
    )
    assert (found.call.input_tokens, found.call.output_tokens, found.call.latency_ms) == (11, 0, 30)
    assert (found.call.job_id, found.call.prompt_id) == (batch.job_id, batch.prompt_id)
    assert found.call.created_at == NOW


def test_the_trace_returns_nested_and_non_ascii_content_exactly(batch: Batch) -> None:
    token_id = batch.token()
    request: dict[str, object] = {
        "system": 'Classify.\n"Quoted" - é 北京',
        "tokens": [{"token_id": str(token_id), "context": "Zoë paid €5", "n": [1, 2.5, None]}],
    }
    response: dict[str, object] = {"results": [{"classification": "PERSON", "ok": True}]}
    new = NewLlmCall(
        job_id=batch.job_id, tier=1, provider="stub", model="small", prompt_id=batch.prompt_id,
        input_tokens=1, output_tokens=1, latency_ms=1, outcome=LlmOutcome.OK, error=None,
        created_at=NOW,
    )  # fmt: skip
    with batch.uow.begin() as tx:
        tx.llm_calls.record(new, request, response)
        (found,) = tx.llm_calls.for_token(token_id)
    assert (found.request, found.response) == (request, response)


def test_a_tokens_calls_are_listed_oldest_first_whatever_order_they_were_stored_in(
    batch: Batch,
) -> None:
    token_id = batch.token()
    third = batch.call(token_id, seconds=30)
    first = batch.call(token_id, seconds=10)
    second = batch.call(token_id, seconds=20)
    assert batch.shown_for(token_id) == [first, second, third]


def test_only_calls_that_carried_the_token_are_listed_for_it(batch: Batch) -> None:
    mine, other = batch.token(0), batch.token(10)
    shared = batch.call(mine, other, seconds=1)
    only_mine = batch.call(mine, seconds=2)
    only_other = batch.call(other, seconds=3)
    assert batch.shown_for(mine) == [shared, only_mine]
    assert batch.shown_for(other) == [shared, only_other]


def test_the_call_that_decided_a_token_is_listed_even_if_its_request_did_not_name_it(
    batch: Batch,
) -> None:
    token_id = batch.token()
    deciding = batch.call(seconds=5)
    with batch.uow.begin() as tx:
        verdict = TokenClassification(
            token_id=token_id, classification=Category.PERSON, confidence=0.9, reasoning="r"
        )
        tx.tokens.classify(token_id, verdict, 1, deciding, later(6))
    assert batch.shown_for(token_id) == [deciding]


def test_a_call_made_for_another_documents_run_is_never_listed_for_this_token(
    seeded: SqlUnitOfWork, batch: Batch
) -> None:
    token_id = batch.token()
    elsewhere = Batch(seeded, "doc-2")
    elsewhere.call(token_id, seconds=1)
    mine = batch.call(token_id, seconds=2)
    assert batch.shown_for(token_id) == [mine]


def test_calls_disappear_from_a_token_once_its_run_is_discarded(batch: Batch) -> None:
    token_id = batch.token()
    batch.call(token_id)
    with batch.uow.begin() as tx:
        tx.tokens.delete_for_run(batch.run_id)
        assert tx.llm_calls.for_token(token_id) == []
