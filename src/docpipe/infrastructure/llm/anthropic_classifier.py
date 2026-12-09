"""Classifier on the Anthropic Messages API with structured output."""

import time
from collections.abc import Callable
from typing import Any, NoReturn

import anthropic
from anthropic.types import Message

from docpipe.domain.entities import ClassificationRequest, ClassificationResponse, LlmUsage
from docpipe.domain.errors import (
    LlmAuthError,
    LlmError,
    LlmInvalidOutput,
    LlmRateLimited,
    LlmRefused,
    LlmTimeout,
    LlmUnavailable,
)
from docpipe.infrastructure.llm.output_schema import (
    output_json_schema,
    parse_output,
    validate_output,
)
from docpipe.infrastructure.llm.prompt_render import render_prompt

Raw = dict[str, object]


def retry_after_seconds(error: anthropic.RateLimitError) -> float | None:
    value = error.response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def raise_mapped(error: anthropic.APIError, raw_request: Raw) -> NoReturn:
    """Turn an SDK error into the domain error the retry logic understands."""
    if isinstance(error, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        raise LlmAuthError(str(error), raw_request=raw_request) from error
    if isinstance(error, anthropic.RateLimitError):
        after = retry_after_seconds(error)
        raise LlmRateLimited(str(error), after, raw_request=raw_request) from error
    if isinstance(error, anthropic.APITimeoutError):
        raise LlmTimeout(str(error), raw_request=raw_request) from error
    if isinstance(error, anthropic.APIConnectionError):
        raise LlmUnavailable(str(error), raw_request=raw_request) from error
    if isinstance(error, anthropic.APIStatusError) and error.status_code >= 500:
        raise LlmUnavailable(str(error), raw_request=raw_request) from error
    raise LlmError(str(error), raw_request=raw_request) from error


def answer_text(message: Message) -> str:
    return next((block.text for block in message.content if block.type == "text"), "")


class AnthropicClassifier:
    def __init__(
        self,
        client: anthropic.Anthropic,
        max_tokens: int = 4096,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._max_tokens = max_tokens
        self._timer = timer
        self._schema = output_json_schema()

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        body = self._body(request)
        started = self._timer()
        try:
            message = self._client.messages.create(**body)
        except anthropic.APIError as error:
            raise_mapped(error, body)
        usage = LlmUsage(
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            latency_ms=round((self._timer() - started) * 1000),
        )
        raw_response: Raw = message.to_dict()
        seen: dict[str, Any] = {"raw_request": body, "raw_response": raw_response, "usage": usage}
        if message.stop_reason == "refusal":
            raise LlmRefused("the model refused the request", **seen)
        if message.stop_reason == "max_tokens":
            raise LlmInvalidOutput("the answer was cut off at max_tokens", **seen)
        try:
            requested = [token.token_id for token in request.tokens]
            results = validate_output(parse_output(answer_text(message)), requested)
        except LlmInvalidOutput as error:
            raise LlmInvalidOutput(str(error), **seen) from error
        return ClassificationResponse(
            results=results, usage=usage, raw_request=body, raw_response=raw_response
        )

    def _body(self, request: ClassificationRequest) -> dict[str, Any]:
        """The request as sent. It holds no credentials, so it is safe to store as the trace."""
        prompt = render_prompt(request.prompt_template, request.tokens)
        return {
            "model": request.model,
            "max_tokens": self._max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": prompt.user}],
            "output_config": {
                "effort": "low",
                "format": {"type": "json_schema", "schema": self._schema},
            },
        }
