"""Storing extracted tokens and moving them through their states, one row per token."""

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError

from docpipe.domain.entities import TokenClassification
from docpipe.domain.enums import Category, NlpConfidence, TokenStatus
from docpipe.domain.records import TokenRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_job, add_llm_call, add_token
from tests.support.db_extra import count_rows, entity, job_of, later, submit


@pytest.fixture
def run_id(seeded: SqlUnitOfWork) -> UUID:
    return submit(seeded).id


def stored(uow: SqlUnitOfWork, run_id: UUID) -> list[TokenRecord]:
    """Every token of a run in position order, read straight from the repository."""
    with uow.begin() as tx:
        found = [
            token for tier in range(4) for token in tx.tokens.next_pending(run_id, tier, 10_000)
        ]
    return sorted(found, key=lambda token: token.char_start)


def get(uow: SqlUnitOfWork, token_id: UUID) -> TokenRecord:
    with uow.begin() as tx:
        token = tx.tokens.get(token_id)
    assert token is not None
    return token


def verdict(
    token_id: UUID, category: Category = Category.PERSON, confidence: float = 0.9
) -> TokenClassification:
    return TokenClassification(
        token_id=token_id, classification=category, confidence=confidence, reasoning="because"
    )


def test_each_extracted_entity_becomes_one_pending_row_with_its_position(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    found = [
        entity(120, 11, text="Maria Lopez", nlp_entity_type="PERSON", page_number=2,
               sentence_number=7),
        entity(0, 9, text="Acme Corp", nlp_confidence=NlpConfidence.HIGH),
    ]  # fmt: skip
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, found)
    first, second = stored(seeded, run_id)
    assert (first.text, first.nlp_entity_type, first.char_start, first.char_end) == (
        "Acme Corp", "ORG", 0, 9,
    )  # fmt: skip
    assert (second.text, second.char_start, second.char_end) == ("Maria Lopez", 120, 131)
    assert (second.page_number, second.sentence_number) == (2, 7)
    for token in (first, second):
        assert (token.run_id, token.status) == (run_id, TokenStatus.PENDING)
        assert (token.classification, token.confidence, token.reasoning) == (None, None, None)
        assert (token.llm_call_id, token.classified_at) == (None, None)


@pytest.mark.parametrize(
    "band,tier",
    [(NlpConfidence.HIGH, 0), (NlpConfidence.LOW, 1), (NlpConfidence.REVIEW, 2)],
)
def test_a_token_starts_on_the_tier_its_confidence_band_calls_for(
    seeded: SqlUnitOfWork, run_id: UUID, band: NlpConfidence, tier: int
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(0, nlp_confidence=band)])
        assert tx.tokens.pending_tiers(run_id) == [tier]
        (token,) = tx.tokens.next_pending(run_id, tier, 10)
    assert (token.nlp_confidence, token.tier) == (band, tier)


def test_inserting_nothing_stores_nothing(seeded: SqlUnitOfWork, run_id: UUID) -> None:
    with seeded.begin() as tx:
        assert tx.tokens.insert_extracted(run_id, []) == 0
        assert tx.tokens.count(run_id) == 0
        assert tx.tokens.pending_tiers(run_id) == []


def test_text_is_stored_exactly_including_non_ascii_and_whitespace(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    name = "Société  Générale\n(北京) 'Ltd'"
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(3, len(name), text=name)])
    assert stored(seeded, run_id)[0].text == name


def test_repeating_an_extraction_adds_no_rows_and_does_not_undo_classification(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    batch = [entity(0), entity(10), entity(20)]
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, batch)
        done = tx.tokens.next_pending(run_id, 1, 1)[0]
        tx.tokens.classify(done.id, verdict(done.id), 1, None, NOW)
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, batch)
        assert tx.tokens.count(run_id) == 3
    again = get(seeded, done.id)
    assert (again.status, again.classification) == (TokenStatus.CLASSIFIED, Category.PERSON)


def test_a_partly_repeated_batch_adds_only_the_tokens_not_stored_yet(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(0, text="kept"), entity(10)])
        tx.tokens.insert_extracted(run_id, [entity(0, text="late"), entity(20), entity(30)])
    tokens = stored(seeded, run_id)
    assert [token.char_start for token in tokens] == [0, 10, 20, 30]
    assert tokens[0].text == "kept", "the token stored first wins"


def test_inserting_reports_how_many_tokens_were_actually_stored(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        first = tx.tokens.insert_extracted(run_id, [entity(0), entity(10)])
        second = tx.tokens.insert_extracted(run_id, [entity(10), entity(20), entity(30)])
        assert tx.tokens.count(run_id) == 4
    assert (first, second) == (2, 2)


def test_the_same_span_twice_in_one_batch_is_stored_once(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(0, text="first"), entity(0)])
    assert [token.text for token in stored(seeded, run_id)] == ["first"]


def test_spans_that_overlap_but_differ_are_separate_tokens(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(0, 5), entity(0, 9), entity(4, 5)])
    spans = [(token.char_start, token.char_end) for token in stored(seeded, run_id)]
    assert sorted(spans) == [(0, 5), (0, 9), (4, 9)]


def test_a_large_document_is_stored_completely_and_can_be_extracted_again(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    many = [entity(index * 10) for index in range(1_203)]
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, many)
        assert tx.tokens.count(run_id) == 1_203
    extra = [entity(100_000 + index * 10) for index in range(7)]
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [*many, *extra])
        assert tx.tokens.count(run_id) == 1_210


def test_the_same_spans_can_be_stored_for_another_run_and_counts_stay_per_run(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    other = submit(seeded, "doc-2").id
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(0), entity(10)])
        tx.tokens.insert_extracted(other, [entity(0)])
        assert (tx.tokens.count(run_id), tx.tokens.count(other)) == (2, 1)
        assert tx.tokens.count(uuid4()) == 0


def test_tokens_cannot_be_stored_for_a_run_that_does_not_exist(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    with pytest.raises(IntegrityError), seeded.begin() as tx:
        tx.tokens.insert_extracted(uuid4(), [entity(0)])
    assert count_rows(clean_db, "tokens") == 0


def test_a_failed_batch_insert_keeps_none_of_its_tokens(
    seeded: SqlUnitOfWork, run_id: UUID, clean_db: Engine
) -> None:
    with pytest.raises(RuntimeError), seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(index * 10) for index in range(600)])
        tx.runs.set_total_tokens(run_id, 600)
        raise RuntimeError("worker died before commit")
    assert count_rows(clean_db, "tokens") == 0
    assert count_rows(clean_db, "runs", "total_tokens is not null") == 0


@pytest.mark.parametrize("category", list(Category))
def test_every_category_the_classifier_may_return_can_be_stored(
    seeded: SqlUnitOfWork, run_id: UUID, category: Category
) -> None:
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id)
        assert tx.tokens.classify(token_id, verdict(token_id, category), 1, None, NOW) is True
    assert get(seeded, token_id).classification is category


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_the_classifiers_confidence_is_stored_as_given(
    seeded: SqlUnitOfWork, run_id: UUID, confidence: float
) -> None:
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id)
        tx.tokens.classify(token_id, verdict(token_id, confidence=confidence), 2, None, later(3))
    token = get(seeded, token_id)
    assert (token.confidence, token.tier, token.classified_at) == (confidence, 2, later(3))


def test_a_token_escalated_twice_is_recorded_on_the_tier_that_finally_decided(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id)
        assert tx.tokens.escalate(token_id, 2) and tx.tokens.escalate(token_id, 3)
        assert tx.tokens.pending_tiers(run_id) == [3]
        tx.tokens.classify(token_id, verdict(token_id, Category.COMPANY), 3, None, NOW)
        assert tx.tokens.pending_tiers(run_id) == []
    token = get(seeded, token_id)
    assert (token.tier, token.classification) == (3, Category.COMPANY)


def test_a_classification_must_reference_a_recorded_llm_call(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id)
    with pytest.raises(IntegrityError), seeded.begin() as tx:
        tx.tokens.classify(token_id, verdict(token_id), 1, uuid4(), NOW)
    assert get(seeded, token_id).status is TokenStatus.PENDING


@pytest.mark.parametrize("write", ["classify", "escalate", "needs_review", "fail"])
@pytest.mark.parametrize("state", ["classified", "needs_review", "failed"])
def test_a_token_that_is_no_longer_pending_refuses_every_write(
    seeded: SqlUnitOfWork, run_id: UUID, state: str, write: str
) -> None:
    category = {"classified": "DATE", "needs_review": "UNKNOWN", "failed": None}[state]
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id, status=state, classification=category, tier=2)
    before = get(seeded, token_id)
    with seeded.begin() as tx:
        if write == "classify":
            changed = tx.tokens.classify(token_id, verdict(token_id), 3, None, later(9))
        elif write == "escalate":
            changed = tx.tokens.escalate(token_id, 3)
        elif write == "needs_review":
            changed = tx.tokens.needs_review(token_id, None, None, later(9))
        else:
            changed = tx.tokens.fail([token_id]) == 1
    assert changed is False
    assert get(seeded, token_id) == before


def test_two_workers_classifying_the_same_token_at_once_store_exactly_one_verdict(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id)
    categories = [Category.PERSON, Category.COMPANY, Category.GPE, Category.DATE] * 2

    def classify(category: Category) -> Category | None:
        with seeded.begin() as tx:
            won = tx.tokens.classify(token_id, verdict(token_id, category), 1, None, NOW)
        return category if won else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [category for category in pool.map(classify, categories) if category]
    assert len(winners) == 1
    assert get(seeded, token_id).classification is winners[0]


def test_failed_tokens_return_to_pending_on_the_tier_where_they_failed(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        conn = tx.connection
        low, escalated = add_token(conn, run_id, 0, 5), add_token(conn, run_id, 10, 15, tier=3)
        done = add_token(conn, run_id, 20, 25, status="classified", classification="DATE")
        assert tx.tokens.fail([low, escalated]) == 2
        assert tx.tokens.pending_tiers(run_id) == []
        assert tx.tokens.reset_failed(run_id) == 2
        assert tx.tokens.pending_tiers(run_id) == [1, 3]
        assert tx.tokens.reset_failed(run_id) == 0, "nothing is failed any more"
    assert get(seeded, escalated).tier == 3
    assert get(seeded, done).status is TokenStatus.CLASSIFIED


def test_resetting_failed_tokens_is_limited_to_the_given_run(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    other = submit(seeded, "doc-2").id
    with seeded.begin() as tx:
        mine = add_token(tx.connection, run_id, status="failed")
        theirs = add_token(tx.connection, other, status="failed")
        assert tx.tokens.reset_failed(run_id) == 1
    assert get(seeded, mine).status is TokenStatus.PENDING
    assert get(seeded, theirs).status is TokenStatus.FAILED


def test_discarding_a_runs_tokens_keeps_the_run_its_jobs_and_other_runs_data(
    seeded: SqlUnitOfWork, run_id: UUID, clean_db: Engine
) -> None:
    other = submit(seeded, "doc-2").id
    with seeded.begin() as tx:
        conn = tx.connection
        prompt_id = tx.config.active_prompt("classify_v1").id
        for run in (run_id, other):
            job_id = add_job(conn, run, "classification", status="running")
            add_llm_call(conn, job_id, prompt_id)
            tx.tokens.insert_extracted(run, [entity(0), entity(10)])
    with seeded.begin() as tx:
        tx.tokens.delete_for_run(run_id)
        tx.tokens.delete_for_run(run_id)
        assert (tx.tokens.count(run_id), tx.tokens.count(other)) == (0, 2)
        assert tx.runs.get(run_id).id == run_id
        assert len(tx.jobs.for_run(run_id)) == 2
    assert count_rows(clean_db, "llm_calls") == 1, "calls of the discarded run go too"
    assert job_of(seeded, other).run_id == other
