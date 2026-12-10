"""Domain errors: what can be caught as what, and what an LLM failure carries for the trace."""

import pytest

from docpipe.domain.entities import LlmUsage
from docpipe.domain.errors import (
    DocumentNotFound,
    DomainError,
    InvalidConfig,
    LeaseLost,
    LlmAuthError,
    LlmError,
    LlmInvalidOutput,
    LlmRateLimited,
    LlmRefused,
    LlmTimeout,
    LlmUnavailable,
    TokenNotFound,
)

LLM_ERRORS = [
    LlmTimeout,
    LlmRateLimited,
    LlmUnavailable,
    LlmAuthError,
    LlmRefused,
    LlmInvalidOutput,
]
USAGE = LlmUsage(input_tokens=12, output_tokens=3, latency_ms=250)


@pytest.mark.parametrize("kind", LLM_ERRORS)
def test_every_classifier_failure_can_be_caught_as_an_llm_error(kind: type[LlmError]) -> None:
    with pytest.raises(LlmError):
        raise kind("boom")
    assert issubclass(kind, DomainError)


@pytest.mark.parametrize("kind", [LeaseLost, DocumentNotFound, TokenNotFound, InvalidConfig])
def test_other_domain_errors_are_not_mistaken_for_llm_failures(kind: type[DomainError]) -> None:
    assert issubclass(kind, DomainError) and not issubclass(kind, LlmError)


@pytest.mark.parametrize("kind", LLM_ERRORS)
def test_the_kinds_of_llm_failure_are_distinct_so_each_can_be_handled_its_own_way(
    kind: type[LlmError],
) -> None:
    others = [other for other in LLM_ERRORS if other is not kind]
    assert not any(issubclass(kind, other) for other in others)


def test_an_llm_error_without_details_has_a_message_and_carries_nothing() -> None:
    error = LlmError()
    assert str(error) == "LLM call failed"
    assert (error.raw_request, error.raw_response, error.usage) == (None, None, None)


@pytest.mark.parametrize(
    "kind", [LlmTimeout, LlmUnavailable, LlmAuthError, LlmRefused, LlmInvalidOutput]
)
def test_an_llm_error_carries_what_was_exchanged_before_it_failed(kind: type[LlmError]) -> None:
    error = kind("bad json", raw_request={"model": "m"}, raw_response={"text": "{"}, usage=USAGE)
    assert (error.raw_request, error.raw_response, error.usage) == (
        {"model": "m"},
        {"text": "{"},
        USAGE,
    )


def test_the_message_of_an_llm_error_does_not_include_the_exchange() -> None:
    error = LlmInvalidOutput("bad json", raw_request={"system": "secret prompt"})
    assert str(error) == "bad json"


def test_a_rate_limit_knows_how_long_the_server_asked_to_wait() -> None:
    error = LlmRateLimited("429", retry_after=7.5, raw_request={"model": "m"})
    assert (str(error), error.retry_after, error.raw_request) == ("429", 7.5, {"model": "m"})
    assert (error.raw_response, error.usage) == (None, None)


def test_a_rate_limit_without_a_retry_after_says_so_with_none_not_zero() -> None:
    error = LlmRateLimited()
    assert str(error) == "rate limited" and error.retry_after is None


def test_a_zero_retry_after_is_kept_as_zero() -> None:
    assert LlmRateLimited("429", retry_after=0.0).retry_after == 0.0
