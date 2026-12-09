"""Classifier that asks the Claude Code CLI. For a developer machine without an API key."""

import json
import subprocess
from collections.abc import Callable
from subprocess import CompletedProcess
from typing import Any

from docpipe.domain.entities import ClassificationRequest, ClassificationResponse, LlmUsage
from docpipe.domain.errors import LlmInvalidOutput, LlmTimeout, LlmUnavailable
from docpipe.infrastructure.llm.output_schema import (
    output_json_schema,
    parse_output,
    validate_output,
)
from docpipe.infrastructure.llm.prompt_render import render_prompt

Runner = Callable[[list[str], str, float], CompletedProcess[str]]
INPUT_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def run_cli(argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
    """Run the CLI as an argument list (no shell), with the prompt on standard input."""
    return subprocess.run(
        argv, input=stdin, capture_output=True, text=True, timeout=timeout, check=False
    )


def cli_usage(reply: dict[str, Any]) -> LlmUsage:
    usage = reply.get("usage") or {}
    return LlmUsage(
        input_tokens=sum(int(usage.get(field) or 0) for field in INPUT_FIELDS),
        output_tokens=int(usage.get("output_tokens") or 0),
        latency_ms=int(reply.get("duration_ms") or 0),
    )


def answer_json(reply: dict[str, Any]) -> str:
    """The structured answer if the CLI gave one, otherwise its plain result text."""
    structured = reply.get("structured_output")
    return json.dumps(structured) if structured is not None else str(reply.get("result") or "")


# The model reads untrusted document text: it gets no tools, no MCP servers and no skills.
# This also removes about 35,000 input tokens of tool descriptions from every call.
NO_TOOLS = ("--tools", "", "--strict-mcp-config", "--disable-slash-commands")


class ClaudeCliClassifier:
    def __init__(self, run: Runner, timeout_s: float = 120) -> None:
        self._run = run
        self._timeout_s = timeout_s
        self._schema = json.dumps(output_json_schema())

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        prompt = render_prompt(request.prompt_template, request.tokens)
        argv = [
            "claude", "-p", "--output-format", "json", "--model", request.model,
            "--json-schema", self._schema, "--system-prompt", prompt.system, *NO_TOOLS,
        ]  # fmt: skip
        raw_request: dict[str, object] = {"argv": argv, "stdin": prompt.user}
        reply = cli_reply(self._run, argv, prompt.user, self._timeout_s, raw_request)
        seen: dict[str, Any] = {"raw_request": raw_request, "raw_response": reply}
        try:
            requested = [token.token_id for token in request.tokens]
            results = validate_output(parse_output(answer_json(reply)), requested)
        except LlmInvalidOutput as error:
            raise LlmInvalidOutput(str(error), usage=cli_usage(reply), **seen) from error
        return ClassificationResponse(results=results, usage=cli_usage(reply), **seen)


def cli_reply(
    run: Runner, argv: list[str], stdin: str, timeout_s: float, raw_request: dict[str, object]
) -> dict[str, Any]:
    """Run the CLI and return its JSON object, mapping each way it can fail."""
    try:
        done = run(argv, stdin, timeout_s)
    except subprocess.TimeoutExpired as error:
        raise LlmTimeout("the Claude CLI timed out", raw_request=raw_request) from error
    except OSError as error:
        raise LlmUnavailable(f"cannot run the Claude CLI: {error}") from error
    if done.returncode != 0:
        raise LlmUnavailable(f"the Claude CLI exited with {done.returncode}")
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError as error:
        raise LlmInvalidOutput("the Claude CLI did not print JSON") from error
    if not isinstance(reply, dict):
        raise LlmInvalidOutput("the Claude CLI printed JSON that is not an object")
    if reply.get("is_error"):
        raise LlmUnavailable("the Claude CLI reported an error", raw_response=reply)
    return reply
