"""Stored records and the token filter: what the boundary accepts and what it turns away."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from docpipe.domain.enums import (
    Category,
    JobStatus,
    LlmOutcome,
    NlpConfidence,
    RunStatus,
    Stage,
    TokenStatus,
)
from docpipe.domain.records import (
    JobRecord,
    LlmCallRecord,
    NewLlmCall,
    NewRun,
    RunRecord,
    TokenFilter,
    TokenRecord,
    TokenView,
)

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def new_run(**overrides: object) -> NewRun:
    fields: dict[str, object] = {
        "document_id": "doc-1",
        "run_number": 1,
        "source_text": "text",
        "text_sha256": "0" * 64,
        "size_bytes": 4,
        "ruleset_version": 1,
        "ladder_version": 1,
        "created_at": NOW,
    }
    return NewRun.model_validate(fields | overrides)


def run_row(**overrides: object) -> dict[str, object]:
    """A runs row as the database driver returns it: plain strings and numbers."""
    row: dict[str, object] = {
        "id": str(uuid4()),
        "document_id": "doc-1",
        "run_number": 1,
        "text_sha256": "0" * 64,
        "size_bytes": 4,
        "status": "classifying",
        "total_tokens": None,
        "processed_count": 0,
        "failed_count": 0,
        "ruleset_version": 1,
        "ladder_version": 1,
        "created_at": NOW,
        "completed_at": None,
    }
    return row | overrides


def token_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": str(uuid4()),
        "run_id": str(uuid4()),
        "text": "Acme Corp",
        "nlp_entity_type": "ORG",
        "char_start": 0,
        "char_end": 9,
        "page_number": 1,
        "sentence_number": 1,
        "nlp_confidence": "high",
        "status": "pending",
        "tier": 0,
        "classification": None,
        "confidence": None,
        "reasoning": None,
        "llm_call_id": None,
        "classified_at": None,
    }
    return row | overrides


def llm_call(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "job_id": uuid4(),
        "tier": 1,
        "provider": "anthropic",
        "model": "claude-x",
        "prompt_id": uuid4(),
        "input_tokens": 10,
        "output_tokens": 5,
        "latency_ms": 20,
        "outcome": "ok",
        "error": None,
        "created_at": NOW,
    }
    return row | overrides


def test_a_filter_without_arguments_asks_for_the_first_fifty_of_everything() -> None:
    flt = TokenFilter()
    assert (flt.limit, flt.offset) == (50, 0)
    narrowing = flt.model_dump(exclude={"limit", "offset"})
    assert set(narrowing.values()) == {None}


@pytest.mark.parametrize("limit", [1, 500])
def test_the_page_size_may_be_anything_from_one_to_five_hundred(limit: int) -> None:
    assert TokenFilter(limit=limit).limit == limit


@pytest.mark.parametrize(
    "bad",
    [{"limit": 0}, {"limit": 501}, {"limit": -1}, {"offset": -1}, {"page": 0}, {"page": -3}],
)
def test_out_of_range_paging_is_rejected(bad: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        TokenFilter.model_validate(bad)


def test_a_filter_parses_the_strings_a_query_string_carries() -> None:
    query = {
        "classification": "COMPANY",
        "status": "needs_review",
        "nlp_confidence": "review",
        "page": "3",
        "limit": "25",
    }
    flt = TokenFilter.model_validate(query)
    assert (flt.classification, flt.status, flt.nlp_confidence) == (
        Category.COMPANY,
        TokenStatus.NEEDS_REVIEW,
        NlpConfidence.REVIEW,
    )
    assert (flt.page, flt.limit) == (3, 25)


@pytest.mark.parametrize(
    "bad",
    [{"classification": "ORG"}, {"classification": "company"}, {"status": "done"},
     {"nlp_confidence": "medium"}, {"document": "doc-1"}],
)  # fmt: skip
def test_a_filter_rejects_unknown_values_and_misspelled_fields(bad: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        TokenFilter.model_validate(bad)


@pytest.mark.parametrize("bad", [{"run_number": 0}, {"size_bytes": -1}])
def test_a_new_run_needs_a_positive_number_and_a_real_size(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        new_run(**bad)


def test_a_new_run_for_an_empty_text_has_size_zero() -> None:
    assert new_run(source_text="", size_bytes=0).size_bytes == 0


def test_a_run_row_becomes_a_typed_record() -> None:
    run = RunRecord.model_validate(run_row(status="completed", completed_at=NOW, total_tokens=7))
    assert (run.status, run.total_tokens, run.completed_at) == (RunStatus.COMPLETED, 7, NOW)


def test_a_run_row_with_a_status_the_code_does_not_know_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RunRecord.model_validate(run_row(status="paused"))


def test_the_run_record_does_not_carry_the_source_text() -> None:
    with pytest.raises(ValidationError):
        RunRecord.model_validate(run_row(source_text="the whole document"))


def test_a_job_row_becomes_a_typed_record() -> None:
    row = {
        "id": str(uuid4()),
        "run_id": str(uuid4()),
        "stage": "classification",
        "status": "running",
        "attempts": 2,
        "checkpoint": None,
        "lease_owner": "worker-1",
        "lease_expires_at": NOW,
        "created_at": NOW,
        "started_at": NOW,
        "ended_at": None,
        "last_error": None,
    }
    job = JobRecord.model_validate(row)
    assert (job.stage, job.status, job.lease_owner) == (
        Stage.CLASSIFICATION,
        JobStatus.RUNNING,
        "worker-1",
    )


def test_an_unclassified_token_has_no_label_and_a_classified_one_has_a_category() -> None:
    pending = TokenRecord.model_validate(token_row())
    done = TokenRecord.model_validate(
        token_row(status="classified", classification="COMPANY", confidence=1.0)
    )
    assert pending.classification is None and pending.status is TokenStatus.PENDING
    assert (done.classification, done.nlp_confidence) == (Category.COMPANY, NlpConfidence.HIGH)


def test_a_token_row_labelled_with_a_raw_nlp_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TokenRecord.model_validate(token_row(classification="ORG"))


def test_a_token_view_is_a_token_plus_the_document_it_belongs_to() -> None:
    view = TokenView.model_validate(token_row(document_id="doc-7"))
    assert (view.document_id, view.text) == ("doc-7", "Acme Corp")
    with pytest.raises(ValidationError):
        TokenView.model_validate(token_row())


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "latency_ms"])
def test_a_call_cannot_cost_or_take_less_than_nothing(field: str) -> None:
    with pytest.raises(ValidationError):
        NewLlmCall.model_validate(llm_call(**{field: -1}))


def test_a_call_parses_its_outcome_and_rejects_an_unknown_one() -> None:
    assert NewLlmCall.model_validate(llm_call(outcome="rate_limited")).outcome is (
        LlmOutcome.RATE_LIMITED
    )
    with pytest.raises(ValidationError):
        NewLlmCall.model_validate(llm_call(outcome="cancelled"))


def test_a_stored_call_is_a_new_call_with_an_id() -> None:
    call_id = uuid4()
    stored = LlmCallRecord.model_validate(llm_call(id=call_id))
    assert stored.id == call_id and stored.model == "claude-x"
    with pytest.raises(ValidationError):
        LlmCallRecord.model_validate(llm_call())


def test_records_cannot_be_changed_after_they_are_read() -> None:
    run = RunRecord.model_validate(run_row())
    with pytest.raises(ValidationError):
        run.status = RunStatus.COMPLETED  # type: ignore[misc]
    assert run.status is RunStatus.CLASSIFYING
