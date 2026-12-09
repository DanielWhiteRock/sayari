"""Generic structured-answer adapters, used by the judge."""

import json
import subprocess
from subprocess import CompletedProcess

import anthropic
import pytest

from docpipe.domain.errors import LlmAuthError, LlmInvalidOutput, LlmRefused, LlmUnavailable
from docpipe.infrastructure.llm.structured import AnthropicStructuredLlm, ClaudeCliStructuredLlm
from tests.support.llm import FakeAnthropic, message, status_error

SCHEMA: dict[str, object] = {"type": "object", "properties": {"passed": {"type": "boolean"}}}
ANSWER = '{"passed": true}'


def test_anthropic_sends_schema_and_returns_data_with_usage() -> None:
    fake = FakeAnthropic(message(ANSWER, tokens_in=70))
    answer = AnthropicStructuredLlm(fake.as_client()).ask("claude-opus-5-5", "SYS", "USER", SCHEMA)
    assert answer.data == {"passed": True}
    assert (answer.usage.input_tokens, answer.usage.output_tokens) == (70, 45)
    call = fake.messages.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["system"] == "SYS"
    assert call["messages"] == [{"role": "user", "content": "USER"}]
    assert call["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert not {"temperature", "top_p", "top_k"} & set(call)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (message("", stop_reason="refusal"), LlmRefused),
        (message('{"passed": tr', stop_reason="max_tokens"), LlmInvalidOutput),
        (message("not json"), LlmInvalidOutput),
        (message("[1, 2]"), LlmInvalidOutput),
        (status_error(anthropic.AuthenticationError, 401), LlmAuthError),
        (status_error(anthropic.InternalServerError, 500), LlmUnavailable),
    ],
)
def test_anthropic_failures_are_typed(reply: object, expected: type[Exception]) -> None:
    fake = FakeAnthropic(reply)  # type: ignore[arg-type]
    with pytest.raises(expected):
        AnthropicStructuredLlm(fake.as_client()).ask("m", "s", "u", SCHEMA)


def test_cli_passes_schema_and_prompt_without_a_shell() -> None:
    seen: dict[str, object] = {}

    def run(argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
        seen.update(argv=argv, stdin=stdin)
        body = {"is_error": False, "duration_ms": 12, "structured_output": {"passed": False},
                "usage": {"input_tokens": 9, "output_tokens": 3}}  # fmt: skip
        return CompletedProcess(argv, 0, stdout=json.dumps(body), stderr="")

    answer = ClaudeCliStructuredLlm(run).ask("claude-opus-5-5", "SYS; rm -rf", "USER", SCHEMA)
    assert answer.data == {"passed": False} and answer.usage.latency_ms == 12
    argv = seen["argv"]
    assert isinstance(argv, list) and argv[:2] == ["claude", "-p"] and seen["stdin"] == "USER"
    assert argv[argv.index("--system-prompt") + 1] == "SYS; rm -rf"
    assert json.loads(argv[argv.index("--json-schema") + 1]) == SCHEMA
    assert argv[-4:] == ["--tools", "", "--strict-mcp-config", "--disable-slash-commands"]


def test_cli_failures_are_typed() -> None:
    def crash(argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, timeout)

    def text_only(argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
        return CompletedProcess(argv, 0, stdout='{"is_error": false, "result": "hi"}', stderr="")

    with pytest.raises(Exception, match="timed out"):
        ClaudeCliStructuredLlm(crash).ask("m", "s", "u", SCHEMA)
    with pytest.raises(LlmInvalidOutput):
        ClaudeCliStructuredLlm(text_only).ask("m", "s", "u", SCHEMA)
