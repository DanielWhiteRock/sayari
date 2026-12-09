"""One question, one JSON answer matching a schema. Used by the evaluation judge."""

import json
import time
from collections.abc import Callable
from typing import Any

import anthropic

from docpipe.domain.entities import LlmUsage
from docpipe.domain.errors import LlmInvalidOutput, LlmRefused
from docpipe.domain.ports import StructuredAnswer
from docpipe.infrastructure.llm.anthropic_classifier import answer_text, raise_mapped
from docpipe.infrastructure.llm.claude_cli_classifier import (
    NO_TOOLS,
    Runner,
    answer_json,
    cli_reply,
    cli_usage,
)


def as_object(text: str, usage: LlmUsage) -> dict[str, object]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise LlmInvalidOutput("the answer is not JSON", usage=usage) from None
    if not isinstance(data, dict):
        raise LlmInvalidOutput("the answer is not a JSON object", usage=usage)
    return data


class AnthropicStructuredLlm:
    def __init__(
        self,
        client: anthropic.Anthropic,
        max_tokens: int = 1024,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._max_tokens = max_tokens
        self._timer = timer

    def ask(
        self, model: str, system: str, user: str, schema: dict[str, object]
    ) -> StructuredAnswer:
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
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
        if message.stop_reason == "refusal":
            raise LlmRefused("the model refused the request", usage=usage)
        if message.stop_reason == "max_tokens":
            raise LlmInvalidOutput("the answer was cut off at max_tokens", usage=usage)
        return StructuredAnswer(data=as_object(answer_text(message), usage), usage=usage)


class ClaudeCliStructuredLlm:
    def __init__(self, run: Runner, timeout_s: float = 120) -> None:
        self._run = run
        self._timeout_s = timeout_s

    def ask(
        self, model: str, system: str, user: str, schema: dict[str, object]
    ) -> StructuredAnswer:
        argv = [
            "claude", "-p", "--output-format", "json", "--model", model,
            "--json-schema", json.dumps(schema), "--system-prompt", system, *NO_TOOLS,
        ]  # fmt: skip
        reply = cli_reply(self._run, argv, user, self._timeout_s, {"argv": argv, "stdin": user})
        usage = cli_usage(reply)
        return StructuredAnswer(data=as_object(answer_json(reply), usage), usage=usage)
