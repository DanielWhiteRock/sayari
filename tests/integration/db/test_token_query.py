"""Reading tokens back: order, paging and filters over several documents."""

from uuid import UUID

import pytest

from docpipe.domain.entities import TokenClassification
from docpipe.domain.enums import Category, NlpConfidence, TokenStatus
from docpipe.domain.records import TokenFilter, TokenPage
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.support.db import NOW, add_token
from tests.support.db_extra import entity, later, submit


def query(uow: SqlUnitOfWork, **filters: object) -> TokenPage:
    with uow.begin() as tx:
        return tx.tokens.query(TokenFilter.model_validate(filters))


def starts(page: TokenPage) -> list[int]:
    return [item.char_start for item in page.items]


@pytest.fixture
def run_id(seeded: SqlUnitOfWork) -> UUID:
    return submit(seeded).id


@pytest.fixture
def library(seeded: SqlUnitOfWork) -> dict[str, UUID]:
    """Two documents with tokens in every state. Starts are unique across both."""
    contract, invoice = submit(seeded, "contract").id, submit(seeded, "invoice", at=later(1)).id
    rows: list[tuple[UUID, int, dict[str, object]]] = [
        (contract, 0, {"status": "classified", "classification": "PERSON"}),
        (contract, 10, {"status": "classified", "classification": "COMPANY",
                        "nlp_entity_type": "ORG", "nlp_confidence": "high", "tier": 0}),
        (contract, 20, {"status": "classified", "classification": "NOT_ENTITY",
                        "nlp_entity_type": "ORG", "page_number": 2}),
        (contract, 30, {"status": "needs_review", "classification": "UNKNOWN",
                        "nlp_confidence": "review", "tier": 3, "page_number": 2}),
        (contract, 40, {"status": "failed", "nlp_confidence": "review", "tier": 2,
                        "page_number": 3}),
        (invoice, 100, {"status": "classified", "classification": "COMPANY",
                        "nlp_entity_type": "ORG"}),
        (invoice, 110, {"nlp_entity_type": "MONEY", "nlp_confidence": "high", "tier": 0}),
        (invoice, 120, {"status": "failed", "nlp_entity_type": "ORG", "page_number": 2}),
    ]  # fmt: skip
    with seeded.begin() as tx:
        for run, start, values in rows:
            add_token(tx.connection, run, start, start + 5, **values)
    return {"contract": contract, "invoice": invoice}


def test_tokens_come_back_in_document_position_order_whatever_order_they_were_stored_in(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    scrambled = [70, 10, 400, 0, 250, 30]
    with seeded.begin() as tx:
        for start in scrambled:
            tx.tokens.insert_extracted(run_id, [entity(start)])
    assert starts(query(seeded, document_id="doc-1")) == sorted(scrambled)


def test_without_a_document_filter_each_documents_tokens_stay_together_and_in_order(
    seeded: SqlUnitOfWork, library: dict[str, UUID]
) -> None:
    page = query(seeded)
    assert page.total == 8
    by_document: dict[str, list[int]] = {}
    for item in page.items:
        by_document.setdefault(item.document_id, []).append(item.char_start)
    assert by_document == {"contract": [0, 10, 20, 30, 40], "invoice": [100, 110, 120]}
    order = [item.document_id for item in page.items]
    assert order in (["contract"] * 5 + ["invoice"] * 3, ["invoice"] * 3 + ["contract"] * 5)


def test_every_served_token_names_its_document_and_run(
    seeded: SqlUnitOfWork, library: dict[str, UUID]
) -> None:
    for item in query(seeded).items:
        assert item.run_id == library[item.document_id]


def test_a_served_token_carries_its_position_and_the_full_classification(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    found = entity(40, 11, text="Maria Lopez", nlp_entity_type="PERSON", page_number=3,
                   sentence_number=9, nlp_confidence=NlpConfidence.REVIEW)  # fmt: skip
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [found])
        token_id = tx.tokens.next_pending(run_id, 2, 1)[0].id
        verdict = TokenClassification(
            token_id=token_id, classification=Category.PERSON, confidence=0.75, reasoning="a name"
        )
        tx.tokens.classify(token_id, verdict, 3, None, later(30))
    (item,) = query(seeded, document_id="doc-1").items
    assert (item.id, item.document_id, item.text) == (token_id, "doc-1", "Maria Lopez")
    assert (item.char_start, item.char_end, item.page_number, item.sentence_number) == (
        40, 51, 3, 9,
    )  # fmt: skip
    assert (item.nlp_entity_type, item.nlp_confidence) == ("PERSON", NlpConfidence.REVIEW)
    assert (item.status, item.classification) == (TokenStatus.CLASSIFIED, Category.PERSON)
    assert (item.confidence, item.reasoning, item.tier) == (0.75, "a name", 3)
    assert (item.llm_call_id, item.classified_at) == (None, later(30))


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({"status": "failed"}, [40, 120]),
        ({"status": "failed", "document_id": "invoice"}, [120]),
        ({"classification": "COMPANY"}, [10, 100]),
        ({"classification": "NOT_ENTITY"}, [20]),
        ({"classification": "UNKNOWN", "status": "needs_review"}, [30]),
        ({"classification": "UNKNOWN", "status": "classified"}, []),
        ({"nlp_confidence": "review"}, [30, 40]),
        ({"nlp_confidence": "high", "nlp_entity_type": "MONEY"}, [110]),
        ({"nlp_entity_type": "ORG"}, [10, 20, 100, 120]),
        ({"nlp_entity_type": "ORG", "page": 2}, [20, 120]),
        ({"nlp_entity_type": "org"}, []),
        ({"page": 3, "document_id": "contract"}, [40]),
        ({"page": 3, "document_id": "invoice"}, []),
        ({"status": "pending"}, [110]),
        (
            {"document_id": "contract", "classification": "COMPANY", "page": 1,
             "status": "classified", "nlp_confidence": "high", "nlp_entity_type": "ORG"},
            [10],
        ),
    ],
)  # fmt: skip
def test_filters_narrow_the_result_and_combine_with_and(
    seeded: SqlUnitOfWork, library: dict[str, UUID], filters: dict[str, object], expected: list[int]
) -> None:
    page = query(seeded, **filters)
    assert sorted(starts(page)) == expected
    assert page.total == len(expected)


def test_the_total_counts_the_whole_filtered_result_not_the_page(
    seeded: SqlUnitOfWork, library: dict[str, UUID]
) -> None:
    page = query(seeded, nlp_entity_type="ORG", limit=1, offset=1)
    assert (page.total, page.limit, page.offset, len(page.items)) == (4, 1, 1, 1)


def test_walking_the_pages_visits_every_token_once_and_in_order(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(index * 10) for index in range(23)])
    seen: list[int] = []
    sizes = []
    for offset in range(0, 30, 5):
        page = query(seeded, document_id="doc-1", limit=5, offset=offset)
        assert page.total == 23
        sizes.append(len(page.items))
        seen.extend(starts(page))
    assert sizes == [5, 5, 5, 5, 3, 0]
    assert seen == [index * 10 for index in range(23)]


def test_paging_a_filtered_result_skips_only_matching_tokens(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        for index in range(12):
            status = "failed" if index % 3 == 0 else "pending"
            add_token(tx.connection, run_id, index * 10, index * 10 + 5, status=status)
    page = query(seeded, status="failed", limit=2, offset=2)
    assert (page.total, starts(page)) == (4, [60, 90])


def test_a_query_without_a_limit_returns_the_first_fifty(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(index * 10) for index in range(60)])
    page = query(seeded, document_id="doc-1")
    assert (page.total, page.limit, page.offset) == (60, 50, 0)
    assert starts(page) == [index * 10 for index in range(50)]


def test_the_largest_allowed_page_returns_five_hundred_tokens(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        tx.tokens.insert_extracted(run_id, [entity(index * 10) for index in range(520)])
    page = query(seeded, limit=500)
    assert (page.total, len(page.items)) == (520, 500)
    assert starts(query(seeded, limit=500, offset=500)) == [index * 10 for index in range(500, 520)]


def test_a_token_changes_which_filters_find_it_as_it_is_processed(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as tx:
        token_id = add_token(tx.connection, run_id)
    assert query(seeded, status="pending").total == 1
    with seeded.begin() as tx:
        tx.tokens.fail([token_id])
    assert query(seeded, status="pending").total == 0
    assert query(seeded, status="failed").total == 1
    with seeded.begin() as tx:
        tx.tokens.reset_failed(run_id)
        tx.tokens.needs_review(token_id, None, None, NOW)
    assert query(seeded, status="needs_review", classification="UNKNOWN").total == 1
    assert query(seeded, status="failed").total == 0


def test_tokens_written_by_an_open_transaction_are_not_served_until_it_commits(
    seeded: SqlUnitOfWork, run_id: UUID
) -> None:
    with seeded.begin() as writer:
        writer.tokens.insert_extracted(run_id, [entity(0), entity(10)])
        assert writer.tokens.query(TokenFilter(document_id="doc-1")).total == 2
        assert query(seeded, document_id="doc-1").total == 0
    assert query(seeded, document_id="doc-1").total == 2
