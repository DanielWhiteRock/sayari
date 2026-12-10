"""Token writes are conditional on pending; reads filter and page."""

from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from docpipe.application.submission import SubmitDocument
from docpipe.domain.entities import TokenClassification
from docpipe.domain.enums import Category, LlmOutcome, NlpConfidence, TokenStatus
from docpipe.domain.records import NewLlmCall, TokenFilter
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_job, add_token
from tests.support.fakes import FakeClock


class World:
    """One submitted document with a classification job and a prompt."""

    def __init__(self, uow: SqlUnitOfWork, document_id: str = "doc-1") -> None:
        self.uow = uow
        self.run_id = SubmitDocument(uow, FakeClock(NOW)).execute(document_id, "Some text.").run.id
        with uow.begin() as tx:
            self.job_id = add_job(tx.connection, self.run_id, "classification", status="running")
            self.prompt_id = tx.config.active_prompt("classify_v1").id

    def token(self, start: int, **overrides: object) -> UUID:
        with self.uow.begin() as tx:
            return add_token(tx.connection, self.run_id, start, start + 5, **overrides)

    def call(self, request: dict[str, object] | None = None, seconds: int = 0) -> UUID:
        new = NewLlmCall(
            job_id=self.job_id, tier=1, provider="stub", model="m", prompt_id=self.prompt_id,
            input_tokens=11, output_tokens=7, latency_ms=30, outcome=LlmOutcome.OK, error=None,
            created_at=NOW + timedelta(seconds=seconds),
        )  # fmt: skip
        with self.uow.begin() as tx:
            return tx.llm_calls.record(new, request or {"tokens": []}, {"results": []})


@pytest.fixture
def world(seeded: SqlUnitOfWork) -> World:
    return World(seeded)


def result(token_id: UUID, category: Category = Category.PERSON) -> TokenClassification:
    return TokenClassification(
        token_id=token_id, classification=category, confidence=0.9, reasoning="named individual"
    )


def test_classify_only_updates_pending_tokens(world: World) -> None:
    token_id, call_id = world.token(0), world.call()
    with world.uow.begin() as tx:
        assert tx.tokens.classify(token_id, result(token_id), 1, call_id, NOW) is True
        other = result(token_id, Category.COMPANY)
        assert tx.tokens.classify(token_id, other, 2, call_id, NOW) is False
        stored = tx.tokens.get(token_id)
    assert stored is not None
    assert stored.status is TokenStatus.CLASSIFIED and stored.classification is Category.PERSON
    assert (stored.confidence, stored.reasoning, stored.tier) == (0.9, "named individual", 1)
    assert stored.llm_call_id == call_id and stored.classified_at == NOW


def test_tier_zero_classification_has_no_llm_call(world: World) -> None:
    token_id = world.token(0, tier=0, nlp_confidence="high")
    with world.uow.begin() as tx:
        assert tx.tokens.classify(token_id, result(token_id), 0, None, NOW) is True
        stored = tx.tokens.get(token_id)
    assert stored is not None and stored.llm_call_id is None and stored.tier == 0


def test_escalate_moves_a_pending_token_up_and_keeps_it_pending(world: World) -> None:
    token_id = world.token(0)
    with world.uow.begin() as tx:
        assert tx.tokens.escalate(token_id, 2) is True
        stored = tx.tokens.get(token_id)
    assert stored is not None and (stored.tier, stored.status) == (2, TokenStatus.PENDING)


def test_escalate_ignores_a_finished_token(world: World) -> None:
    token_id = world.token(0, status="classified", classification="PERSON")
    with world.uow.begin() as tx:
        assert tx.tokens.escalate(token_id, 3) is False


def test_needs_review_without_an_answer_marks_unknown(world: World) -> None:
    token_id, call_id = world.token(0, tier=3), world.call()
    with world.uow.begin() as tx:
        assert tx.tokens.needs_review(token_id, None, call_id, NOW) is True
        assert tx.tokens.needs_review(token_id, None, call_id, NOW) is False
        stored = tx.tokens.get(token_id)
    assert stored is not None
    assert stored.status is TokenStatus.NEEDS_REVIEW and stored.classification is Category.UNKNOWN
    assert stored.llm_call_id == call_id and stored.classified_at == NOW


def test_needs_review_keeps_the_top_tiers_best_answer_for_the_reviewer(world: World) -> None:
    token_id, call_id = world.token(0, tier=3), world.call()
    guess = TokenClassification(
        token_id=token_id, classification=Category.GPE, confidence=0.6, reasoning="A city."
    )
    with world.uow.begin() as tx:
        assert tx.tokens.needs_review(token_id, guess, call_id, NOW) is True
        stored = tx.tokens.get(token_id)
    assert stored is not None
    assert (stored.status, stored.classification) == (TokenStatus.NEEDS_REVIEW, Category.GPE)
    assert (stored.confidence, stored.reasoning, stored.tier) == (0.6, "A city.", 3)


def test_fail_only_touches_pending_tokens_in_the_list(world: World) -> None:
    first, second, done = world.token(0), world.token(10), world.token(20, status="classified")
    untouched = world.token(30)
    with world.uow.begin() as tx:
        assert tx.tokens.fail([first, second, done]) == 2
        assert tx.tokens.fail([]) == 0
        statuses = [tx.tokens.get(item) for item in (first, second, done, untouched)]
    assert [item.status.value for item in statuses if item] == [
        "failed", "failed", "classified", "pending",
    ]  # fmt: skip


def test_pending_tiers_are_distinct_and_ascending(world: World) -> None:
    world.token(0, tier=2)
    world.token(10, tier=0)
    world.token(20, tier=2)
    world.token(30, tier=1, status="classified")
    with world.uow.begin() as tx:
        assert tx.tokens.pending_tiers(world.run_id) == [0, 2]
        assert tx.tokens.pending_tiers(uuid4()) == []


def test_next_pending_is_ordered_and_tier_scoped(world: World) -> None:
    late, early = world.token(50), world.token(10)
    world.token(20, tier=2)
    world.token(30, status="classified")
    middle = world.token(40)
    with world.uow.begin() as tx:
        assert [item.id for item in tx.tokens.next_pending(world.run_id, 1, 10)] == [
            early, middle, late,
        ]  # fmt: skip
        assert [item.id for item in tx.tokens.next_pending(world.run_id, 1, 2)] == [early, middle]
        assert tx.tokens.next_pending(world.run_id, 3, 10) == []


def test_next_pending_is_scoped_to_the_run(seeded: SqlUnitOfWork) -> None:
    first, second = World(seeded, "doc-1"), World(seeded, "doc-2")
    mine = first.token(0)
    second.token(0)
    with seeded.begin() as tx:
        assert [item.id for item in tx.tokens.next_pending(first.run_id, 1, 10)] == [mine]


def test_get_unknown_token_is_none(world: World) -> None:
    with world.uow.begin() as tx:
        assert tx.tokens.get(uuid4()) is None


def fill(world: World) -> None:
    world.token(0, status="classified", classification="PERSON", page_number=1)
    world.token(10, status="classified", classification="COMPANY", page_number=1,
                nlp_entity_type="ORG", nlp_confidence="high")  # fmt: skip
    world.token(20, status="classified", classification="PERSON", page_number=2)
    world.token(30, page_number=2, nlp_confidence="review", nlp_entity_type="ADDRESS")
    world.token(40, status="needs_review", classification="UNKNOWN", page_number=3)


def query(world: World, **filters: object) -> list[int]:
    with world.uow.begin() as tx:
        page = tx.tokens.query(TokenFilter(document_id="doc-1", **filters))
    return [item.char_start for item in page.items]


def test_query_filters(world: World) -> None:
    fill(world)
    assert query(world) == [0, 10, 20, 30, 40]
    assert query(world, classification=Category.PERSON) == [0, 20]
    assert query(world, page=2) == [20, 30]
    assert query(world, status=TokenStatus.PENDING) == [30]
    assert query(world, nlp_confidence=NlpConfidence.HIGH) == [10]
    assert query(world, nlp_entity_type="ADDRESS") == [30]
    assert query(world, classification=Category.PERSON, page=2) == [20]
    assert query(world, classification=Category.MONEY) == []


def test_query_pagination_and_total(world: World) -> None:
    fill(world)
    with world.uow.begin() as tx:
        page = tx.tokens.query(TokenFilter(document_id="doc-1", limit=2, offset=3))
        beyond = tx.tokens.query(TokenFilter(document_id="doc-1", limit=2, offset=10))
    assert (page.total, page.limit, page.offset) == (5, 2, 3)
    assert [item.char_start for item in page.items] == [30, 40]
    assert beyond.total == 5 and beyond.items == []


def test_query_for_a_document_only_sees_its_current_run(seeded: SqlUnitOfWork) -> None:
    first, second = World(seeded, "doc-1"), World(seeded, "doc-2")
    first.token(0)
    second.token(0)
    second.token(10)
    with seeded.begin() as tx:
        assert tx.tokens.query(TokenFilter(document_id="doc-2")).total == 2
        assert tx.tokens.query(TokenFilter(document_id="doc-1")).total == 1
        assert tx.tokens.query(TokenFilter(document_id="nope")).total == 0
        assert tx.tokens.query(TokenFilter()).total == 3


def test_query_without_document_skips_runs_that_are_not_current(world: World) -> None:
    world.token(0)
    with world.uow.begin() as tx:
        tx.connection.execute(text("update documents set current_run_id = null"))
        assert tx.tokens.query(TokenFilter()).total == 0


def test_record_stores_the_call_and_its_trace(world: World) -> None:
    call_id = world.call({"system": "s", "tokens": ["a"]})
    with world.uow.begin() as tx:
        row = tx.connection.execute(text("select * from llm_calls")).one()
        trace = tx.connection.execute(text("select * from llm_traces")).one()
    assert row.id == call_id and (row.input_tokens, row.output_tokens, row.latency_ms) == (
        11,
        7,
        30,
    )
    assert (row.provider, row.model, row.outcome, row.tier) == ("stub", "m", "ok", 1)
    assert trace.llm_call_id == call_id and trace.request == {"system": "s", "tokens": ["a"]}
    assert trace.response == {"results": []}


def test_for_token_returns_calls_with_full_trace(world: World) -> None:
    token_id, other = world.token(0), world.token(10)
    first = world.call({"tokens": [{"token_id": str(token_id)}, {"token_id": str(other)}]})
    second = world.call({"tokens": [{"token_id": str(token_id)}]}, seconds=5)
    world.call({"tokens": [{"token_id": str(other)}]}, seconds=9)
    with world.uow.begin() as tx:
        tx.tokens.classify(token_id, result(token_id), 2, second, NOW)
        found = tx.llm_calls.for_token(token_id)
    assert [item.call.id for item in found] == [first, second]
    assert found[1].request == {"tokens": [{"token_id": str(token_id)}]}
    assert found[0].call.input_tokens == 11 and found[0].response == {"results": []}


def test_for_token_of_a_rule_labelled_or_unknown_token_is_empty(world: World) -> None:
    token_id = world.token(0, tier=0)
    with world.uow.begin() as tx:
        assert tx.llm_calls.for_token(token_id) == []
        assert tx.llm_calls.for_token(uuid4()) == []


def test_delete_for_run_removes_calls_and_traces(seeded: SqlUnitOfWork) -> None:
    gone, kept = World(seeded, "doc-1"), World(seeded, "doc-2")
    token_id = gone.token(0)
    call_id = gone.call()
    kept.token(0)
    kept.call()
    with seeded.begin() as tx:
        tx.tokens.classify(token_id, result(token_id), 1, call_id, NOW)
        tx.tokens.delete_for_run(gone.run_id)
        counts = [
            tx.connection.execute(text(f"select count(*) from {name}")).scalar_one()
            for name in ("tokens", "llm_calls", "llm_traces")
        ]
    assert counts == [1, 1, 1]
