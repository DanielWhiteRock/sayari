"""Reading tokens and the LLM calls behind one token."""

from uuid import uuid4

import pytest

from docpipe.application.token_reads import GetTokenTrace, ListTokens
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
from docpipe.domain.enums import Category, LlmOutcome, TokenStatus
from docpipe.domain.errors import DocumentNotFound, LlmTimeout, TokenNotFound
from docpipe.domain.records import TokenFilter
from tests.support.classification import SpyClassifier, respond
from tests.unit.application.conftest import HIGH, LOW, Phrases, World

TEXT = "John Smith works at Acme Corp.\n\nJane Doe left."
PHRASES: Phrases = {
    "John Smith": ("PERSON", LOW),
    "Acme Corp": ("ORG", HIGH),
    "Jane Doe": ("PERSON", LOW),
}


def classified(world: World, spy: SpyClassifier | None = None, document_id: str = "doc-1") -> None:
    job = world.extracted(TEXT, PHRASES, document_id)
    world.classification(spy or SpyClassifier()).execute(job.id, "w1")


def unsure_at_first(request: ClassificationRequest) -> ClassificationResponse:
    return respond(request, confidence=0.5 if request.model == "model-1" else 0.9)


def test_listing_tokens_of_a_document_that_does_not_exist_is_an_error(world: World) -> None:
    classified(world)
    with pytest.raises(DocumentNotFound, match="'doc-9'"):
        ListTokens(world.uow).execute(TokenFilter(document_id="doc-9"))


def test_listing_tokens_of_a_document_without_a_run_is_an_error(world: World) -> None:
    with world.uow.begin() as tx:
        tx.documents.create("half-made", world.clock.now())
    with pytest.raises(DocumentNotFound):
        ListTokens(world.uow).execute(TokenFilter(document_id="half-made"))


def test_a_document_that_has_no_tokens_yet_lists_an_empty_page(world: World) -> None:
    world.submit(TEXT)
    page = ListTokens(world.uow).execute(TokenFilter(document_id="doc-1", limit=20, offset=5))
    assert (page.total, page.items, page.limit, page.offset) == (0, [], 20, 5)


def test_a_documents_tokens_come_in_document_order_labelled_with_its_id(world: World) -> None:
    classified(world, document_id="doc-1")
    classified(world, document_id="doc-2")
    page = ListTokens(world.uow).execute(TokenFilter(document_id="doc-2"))
    assert page.total == 3
    assert [(item.document_id, item.text) for item in page.items] == [
        ("doc-2", "John Smith"),
        ("doc-2", "Acme Corp"),
        ("doc-2", "Jane Doe"),
    ]


def test_without_a_document_filter_tokens_of_every_current_run_are_listed(world: World) -> None:
    classified(world, document_id="doc-1")
    classified(world, document_id="doc-2")
    page = ListTokens(world.uow).execute(TokenFilter(classification=Category.COMPANY))
    assert sorted(item.document_id for item in page.items) == ["doc-1", "doc-2"]
    assert {item.text for item in page.items} == {"Acme Corp"}


def test_the_trace_of_an_unknown_token_is_an_error_naming_it(world: World) -> None:
    missing = uuid4()
    with pytest.raises(TokenNotFound, match=str(missing)):
        GetTokenTrace(world.uow).execute(missing)


def test_a_rule_labelled_token_has_an_empty_trace(world: World) -> None:
    classified(world)
    acme = world.tokens()[1]
    trace = GetTokenTrace(world.uow).execute(acme.id)
    assert (trace.token_id, trace.calls) == (acme.id, [])


def test_a_pending_token_has_an_empty_trace(world: World) -> None:
    world.extracted(TEXT, PHRASES)
    john = world.tokens()[0]
    assert john.status is TokenStatus.PENDING
    assert GetTokenTrace(world.uow).execute(john.id).calls == []


def test_the_trace_names_the_prompt_and_shows_the_exact_exchange(world: World) -> None:
    classified(world)
    john, _, jane = world.tokens()
    (call,) = GetTokenTrace(world.uow).execute(john.id).calls
    assert (call.id, call.tier, call.provider, call.model) == (
        john.llm_call_id,
        1,
        "spy",
        "model-1",
    )
    assert (call.prompt_name, call.prompt_version) == ("classify_v1", 1)
    assert (call.input_tokens, call.output_tokens, call.latency_ms) == (100, 20, 30)
    assert (call.outcome, call.error, call.created_at) == (LlmOutcome.OK, None, world.clock.now())
    assert call.request == {"model": "model-1", "token_ids": [str(john.id), str(jane.id)]}
    assert call.response == {"n": 2}


def test_the_trace_of_an_escalated_token_lists_every_tier_it_went_through(world: World) -> None:
    classified(world, SpyClassifier(unsure_at_first))
    john = world.tokens()[0]
    calls = GetTokenTrace(world.uow).execute(john.id).calls
    assert [(call.tier, call.model) for call in calls] == [(1, "model-1"), (2, "model-2")]
    assert calls[-1].id == john.llm_call_id


def test_failed_tries_appear_in_the_trace_with_their_error(world: World) -> None:
    spy = SpyClassifier()

    def times_out_once(request: ClassificationRequest) -> ClassificationResponse:
        if len(spy.requests) == 1:
            raise LlmTimeout("read timed out")
        return respond(request)

    spy.behaviour = times_out_once
    classified(world, spy)
    calls = GetTokenTrace(world.uow).execute(world.tokens()[0].id).calls
    assert [(call.outcome, call.error) for call in calls] == [
        (LlmOutcome.TIMEOUT, "read timed out"),
        (LlmOutcome.OK, None),
    ]
    assert calls[0].response == {"error": "read timed out"}
