"""The Claude CLI adapter: argument list, stdin, and failure mapping."""

import json
import subprocess
from subprocess import CompletedProcess
from typing import Any, cast

import pytest

from docpipe.domain.errors import LlmInvalidOutput, LlmTimeout, LlmUnavailable
from docpipe.infrastructure.llm.claude_cli_classifier import ClaudeCliClassifier
from tests.support.llm import example_tokens, output_for, request_for

TOKENS = example_tokens()
IDS = [item.token_id for item in TOKENS]
REQUEST = request_for(TOKENS, model="claude-haiku-5-5")


def cli_json(**overrides: Any) -> str:
    body: dict[str, Any] = {
        "type": "result",
        "is_error": False,
        "duration_ms": 1930,
        "usage": {"input_tokens": 2, "cache_creation_input_tokens": 300,
                  "cache_read_input_tokens": 40, "output_tokens": 184},
        "structured_output": output_for(IDS).model_dump(mode="json"),
    }  # fmt: skip
    body.update(overrides)
    return json.dumps(body)


class FakeRun:
    def __init__(self, stdout: str = "", returncode: int = 0, error: Exception | None = None):
        self._stdout, self._returncode, self._error = stdout, returncode, error
        self.calls: list[tuple[list[str], str, float]] = []

    def __call__(self, argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
        self.calls.append((argv, stdin, timeout))
        if self._error:
            raise self._error
        return CompletedProcess(argv, self._returncode, stdout=self._stdout, stderr="oops")


def test_cli_builds_argv_without_shell_and_sends_prompt_on_stdin() -> None:
    run = FakeRun(cli_json())
    ClaudeCliClassifier(run, timeout_s=33).classify(REQUEST)
    argv, stdin, timeout = run.calls[0]
    assert argv[:6] == ["claude", "-p", "--output-format", "json", "--model", "claude-haiku-5-5"]
    assert argv[6] == "--json-schema" and json.loads(argv[7])["type"] == "object"
    assert argv[8:10] == ["--system-prompt", REQUEST.prompt_template]
    assert argv[10:] == ["--tools", "", "--strict-mcp-config", "--disable-slash-commands"], (
        "the model reads untrusted document text, so it gets no tools, MCP servers or skills"
    )
    assert "Acme Corp" in stdin and all("Acme Corp" not in item for item in argv)
    assert timeout == 33


def test_cli_returns_results_usage_and_latency() -> None:
    response = ClaudeCliClassifier(FakeRun(cli_json())).classify(REQUEST)
    assert [item.token_id for item in response.results] == IDS
    usage = response.usage
    assert (usage.input_tokens, usage.output_tokens, usage.latency_ms) == (342, 184, 1930)
    argv = cast(list[str], response.raw_request["argv"])
    assert argv[0] == "claude" and "stdin" in response.raw_request
    assert response.raw_response["is_error"] is False


def test_cli_falls_back_to_the_result_text_when_structured_output_is_absent() -> None:
    text = json.dumps(output_for(IDS).model_dump(mode="json"))
    run = FakeRun(cli_json(structured_output=None, result=text))
    assert len(ClaudeCliClassifier(run).classify(REQUEST).results) == 3


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (FakeRun(returncode=1), LlmUnavailable),
        (FakeRun(cli_json(is_error=True)), LlmUnavailable),
        (FakeRun(error=FileNotFoundError("claude")), LlmUnavailable),
        (FakeRun(error=subprocess.TimeoutExpired("claude", 5)), LlmTimeout),
        (FakeRun("this is not json"), LlmInvalidOutput),
        (FakeRun("[1, 2]"), LlmInvalidOutput),
        (FakeRun(cli_json(structured_output=None)), LlmInvalidOutput),
        (FakeRun(cli_json(structured_output={"results": []})), LlmInvalidOutput),
    ],
)
def test_cli_nonzero_exit_timeout_and_bad_json(run: FakeRun, expected: type[Exception]) -> None:
    with pytest.raises(expected):
        ClaudeCliClassifier(run).classify(REQUEST)
