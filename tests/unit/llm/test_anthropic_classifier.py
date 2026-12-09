"""The Anthropic adapter: request shape, usage, and error mapping."""

import anthropic
import pytest

from docpipe.domain.errors import (
    LlmAuthError,
    LlmError,
    LlmInvalidOutput,
    LlmRateLimited,
    LlmRefused,
    LlmTimeout,
    LlmUnavailable,
)
from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier
from tests.support.llm import (
    HTTP_REQUEST,
    FakeAnthropic,
    as_json,
    example_tokens,
    message,
    output_for,
    request_for,
    status_error,
)

TOKENS = example_tokens()
IDS = [item.token_id for item in TOKENS]
REQUEST = request_for(TOKENS, model="claude-haiku-5-5")
GOOD = message(as_json(output_for(IDS)))


def classifier(fake: FakeAnthropic, ticks: list[float] | None = None) -> AnthropicClassifier:
    times = iter(ticks or [10.0, 10.25])
    return AnthropicClassifier(fake.as_client(), max_tokens=2048, timer=lambda: next(times))


def test_returns_one_validated_result_per_token() -> None:
    response = classifier(FakeAnthropic(GOOD)).classify(REQUEST)
    assert [item.token_id for item in response.results] == IDS


def test_anthropic_reads_usage_and_measures_latency() -> None:
    usage = classifier(FakeAnthropic(GOOD), [3.0, 3.75]).classify(REQUEST).usage
    assert (usage.input_tokens, usage.output_tokens, usage.latency_ms) == (120, 45, 750)


def test_request_uses_structured_output_low_effort_and_no_sampling_parameters() -> None:
    fake = FakeAnthropic(GOOD)
    classifier(fake).classify(REQUEST)
    sent = fake.messages.calls[0]
    assert sent["model"] == "claude-haiku-5-5" and sent["max_tokens"] == 2048
    assert sent["system"] == REQUEST.prompt_template
    assert sent["messages"][0]["role"] == "user" and "Acme Corp" in sent["messages"][0]["content"]
    assert sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert not {"temperature", "top_p", "top_k", "tool_choice", "thinking"} & set(sent)


def test_anthropic_trace_has_no_api_key() -> None:
    fake = FakeAnthropic(GOOD)
    response = classifier(fake).classify(REQUEST)
    assert FakeAnthropic.api_key not in str(response.raw_request)
    assert response.raw_request["model"] == "claude-haiku-5-5"
    assert response.raw_response["stop_reason"] == "end_turn"
    assert "Acme Corp" in str(response.raw_request)


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (status_error(anthropic.AuthenticationError, 401), LlmAuthError),
        (status_error(anthropic.PermissionDeniedError, 403), LlmAuthError),
        (status_error(anthropic.RateLimitError, 429), LlmRateLimited),
        (anthropic.APITimeoutError(HTTP_REQUEST), LlmTimeout),
        (anthropic.APIConnectionError(request=HTTP_REQUEST), LlmUnavailable),
        (status_error(anthropic.InternalServerError, 500), LlmUnavailable),
        (status_error(anthropic.APIStatusError, 529), LlmUnavailable),
    ],
)
def test_anthropic_maps_each_sdk_error(raised: Exception, expected: type[LlmError]) -> None:
    with pytest.raises(expected) as caught:
        classifier(FakeAnthropic(raised)).classify(REQUEST)
    assert type(caught.value) is expected


def test_a_client_error_that_cannot_be_retried_is_a_plain_llm_error() -> None:
    with pytest.raises(LlmError) as caught:
        classifier(FakeAnthropic(status_error(anthropic.BadRequestError, 400))).classify(REQUEST)
    assert type(caught.value) is LlmError


def test_rate_limit_carries_the_retry_after_header() -> None:
    limited = status_error(anthropic.RateLimitError, 429, **{"retry-after": "7"})
    with pytest.raises(LlmRateLimited) as caught:
        classifier(FakeAnthropic(limited)).classify(REQUEST)
    assert caught.value.retry_after == 7.0


def test_rate_limit_without_a_usable_header_has_no_retry_after() -> None:
    limited = status_error(anthropic.RateLimitError, 429, **{"retry-after": "soon"})
    with pytest.raises(LlmRateLimited) as caught:
        classifier(FakeAnthropic(limited)).classify(REQUEST)
    assert caught.value.retry_after is None


def test_anthropic_refusal_raises_llm_refused() -> None:
    with pytest.raises(LlmRefused) as caught:
        classifier(FakeAnthropic(message("I can't help.", "refusal"))).classify(REQUEST)
    assert caught.value.raw_response is not None and caught.value.raw_request is not None


@pytest.mark.parametrize(
    "reply",
    [
        message(as_json(output_for(IDS))[:-20], "max_tokens"),
        message("Sure! Here are the results."),
        message(""),
        message(as_json(output_for(IDS[:2]))),
    ],
)
def test_truncated_malformed_empty_or_incomplete_answers_are_invalid_output(
    reply: anthropic.types.Message,
) -> None:
    with pytest.raises(LlmInvalidOutput) as caught:
        classifier(FakeAnthropic(reply)).classify(REQUEST)
    assert caught.value.raw_response is not None
    assert caught.value.usage is not None and caught.value.usage.input_tokens == 120
