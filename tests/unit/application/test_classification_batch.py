"""The pure pieces of one batch: the rule label, the request, the call row and its trace."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from docpipe.application.classification_batch import (
    RULE_REASONING,
    build_request,
    call_row,
    rule_label,
    trace_of,
)
from docpipe.application.context import OffsetContextBuilder
from docpipe.application.llm_retry import AttemptRecord
from docpipe.domain.config_models import Tier
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import Category, ContextScope, LlmOutcome, NlpConfidence, TokenStatus
from docpipe.domain.records import TokenRecord

SOURCE = "Intro line.\n\nJohn Smith works at Acme Corp. He is busy.\n\nOutro."
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
PROMPT_ID = uuid4()


def token(text: str, nlp_type: str = "PERSON") -> TokenRecord:
    start = SOURCE.index(text)
    return TokenRecord(
        id=uuid4(),
        run_id=uuid4(),
        text=text,
        nlp_entity_type=nlp_type,
        char_start=start,
        char_end=start + len(text),
        page_number=1,
        sentence_number=1,
        nlp_confidence=NlpConfidence.LOW,
        status=TokenStatus.PENDING,
        tier=1,
        classification=None,
        confidence=None,
        reasoning=None,
        llm_call_id=None,
        classified_at=None,
    )


def tier(scope: ContextScope, level: int = 1) -> Tier:
    return Tier(
        level=level,
        model="tier-model",
        prompt_id=PROMPT_ID,
        context_scope=scope,
        accept_threshold=0.8,
        batch_size=10,
    )


def attempt(**overrides: object) -> AttemptRecord:
    fields: dict[str, object] = {
        "outcome": LlmOutcome.OK,
        "error": None,
        "usage": LlmUsage(input_tokens=120, output_tokens=45, latency_ms=800),
        "raw_request": {"messages": ["hello"]},
        "raw_response": {"content": "hi"},
    }
    return AttemptRecord.model_validate(fields | overrides)


@pytest.mark.parametrize(
    ("nlp_type", "category"),
    [
        ("ORG", Category.COMPANY),
        ("PERSON", Category.PERSON),
        ("MONEY", Category.MONEY),
        ("MISC", Category.UNKNOWN),
    ],
)
def test_rule_label_is_the_tokens_own_type_with_full_confidence(
    nlp_type: str, category: Category
) -> None:
    item = token("Acme Corp", nlp_type)
    label = rule_label(item)
    assert (label.token_id, label.classification, label.confidence, label.reasoning) == (
        item.id,
        category,
        1.0,
        RULE_REASONING,
    )


@pytest.mark.parametrize(
    ("scope", "context"),
    [
        (ContextScope.NONE, ""),
        (ContextScope.SENTENCE, "John Smith works at Acme Corp."),
        (ContextScope.PARAGRAPH, "John Smith works at Acme Corp. He is busy."),
        (ContextScope.SECTION, SOURCE),
    ],
)
def test_request_gives_each_token_the_context_of_the_tiers_scope(
    scope: ContextScope, context: str
) -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    request = build_request([token("John Smith")], tier(scope), "m", "T", SOURCE, builder)
    assert request.tokens[0].context == context


def test_request_keeps_token_order_identity_and_the_given_model_and_template() -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    acme, john = token("Acme Corp", "ORG"), token("John Smith")
    request = build_request(
        [acme, john], tier(ContextScope.SENTENCE), "chosen-model", "Template.", SOURCE, builder
    )
    assert (request.model, request.prompt_template) == ("chosen-model", "Template.")
    assert [(t.token_id, t.text, t.nlp_entity_type) for t in request.tokens] == [
        (acme.id, "Acme Corp", "ORG"),
        (john.id, "John Smith", "PERSON"),
    ]


def test_request_context_comes_from_the_tokens_offsets_not_from_its_text() -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    shifted = token("John Smith").model_copy(
        update={"char_start": SOURCE.index("Outro"), "char_end": len(SOURCE)}
    )
    request = build_request([shifted], tier(ContextScope.SENTENCE), "m", "T", SOURCE, builder)
    assert request.tokens[0].context == "Outro."


def test_request_refuses_a_token_whose_offsets_lie_outside_the_text() -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    beyond = token("Outro").model_copy(update={"char_end": len(SOURCE) + 1})
    with pytest.raises(ValueError, match="outside the source text"):
        build_request([beyond], tier(ContextScope.SENTENCE), "m", "T", SOURCE, builder)


def test_call_row_carries_the_attempts_usage_and_where_it_happened() -> None:
    job_id = uuid4()
    row = call_row(attempt(), job_id, 2, "anthropic", "claude-x", PROMPT_ID, NOW)
    assert (row.job_id, row.tier, row.provider, row.model, row.prompt_id) == (
        job_id,
        2,
        "anthropic",
        "claude-x",
        PROMPT_ID,
    )
    assert (row.input_tokens, row.output_tokens, row.latency_ms) == (120, 45, 800)
    assert (row.outcome, row.error, row.created_at) == (LlmOutcome.OK, None, NOW)


def test_call_row_of_a_try_without_usage_costs_nothing() -> None:
    failed = attempt(outcome=LlmOutcome.TIMEOUT, error="timed out", usage=None)
    row = call_row(failed, uuid4(), 1, "anthropic", "claude-x", PROMPT_ID, NOW)
    assert (row.input_tokens, row.output_tokens, row.latency_ms) == (0, 0, 0)
    assert (row.outcome, row.error) == (LlmOutcome.TIMEOUT, "timed out")


def test_trace_is_the_raw_exchange_when_there_was_one() -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    request = build_request(
        [token("John Smith")], tier(ContextScope.NONE), "m", "T", SOURCE, builder
    )
    assert trace_of(attempt(), request) == ({"messages": ["hello"]}, {"content": "hi"})


def test_trace_of_a_try_that_sent_nothing_names_the_model_and_every_token() -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    john, acme = token("John Smith"), token("Acme Corp", "ORG")
    request = build_request(
        [john, acme], tier(ContextScope.NONE), "tier-model", "T", SOURCE, builder
    )
    failed = attempt(
        outcome=LlmOutcome.TIMEOUT, error="timed out", raw_request=None, raw_response=None
    )
    sent, received = trace_of(failed, request)
    assert sent == {"model": "tier-model", "token_ids": [str(john.id), str(acme.id)]}
    assert received == {"error": "timed out"}


def test_trace_keeps_the_sent_request_when_only_the_response_is_missing() -> None:
    builder = OffsetContextBuilder(max_sentence_chars=500)
    request = build_request(
        [token("John Smith")], tier(ContextScope.NONE), "m", "T", SOURCE, builder
    )
    refused = attempt(outcome=LlmOutcome.REFUSED, error="refused", raw_response=None)
    assert trace_of(refused, request) == ({"messages": ["hello"]}, {"error": "refused"})
