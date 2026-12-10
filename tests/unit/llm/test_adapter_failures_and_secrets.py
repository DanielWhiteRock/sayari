"""How the adapters fail, what they keep for the trace, and what they never reveal.

Two things must never leave an adapter except inside the stored trace: the document's
text and the API key. That covers log lines, anything printed, and the message of every
error, since error messages are logged and stored on the job.
"""

import json
import logging
import subprocess

import anthropic
import pytest
from anthropic.types import Message

from docpipe.domain.entities import ClassificationRequest
from docpipe.domain.errors import (
    LlmError,
    LlmInvalidOutput,
    LlmRateLimited,
    LlmRefused,
    LlmTimeout,
    LlmUnavailable,
)
from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier, answer_text
from docpipe.infrastructure.llm.claude_cli_classifier import (
    ClaudeCliClassifier,
    answer_json,
    cli_usage,
)
from tests.support.llm import (
    HTTP_REQUEST,
    FakeAnthropic,
    as_json,
    message,
    output_for,
    request_for,
    status_error,
    token,
)
from tests.unit.llm.test_adapter_bad_answers import CliRun, cli_stdout

DOCUMENT_TEXT = "Quillfeather-Okonkwo owes 4,815,162,342 to account ZX-99-TOPSECRET"
TOKENS = [token("Quillfeather-Okonkwo", "PERSON", DOCUMENT_TEXT)]
IDS = [item.token_id for item in TOKENS]
REQUEST = request_for(TOKENS, model="claude-haiku-5-5")
GOOD = as_json(output_for(IDS))
PRIVATE = ["Quillfeather", "4,815,162,342", "TOPSECRET", FakeAnthropic.api_key]


def anthropic_outcomes() -> list[Message | Exception]:
    return [
        message(GOOD),
        message(f"I cannot classify {DOCUMENT_TEXT}", "refusal"),
        message(GOOD[:-9], "max_tokens"),
        message(f"Here you go: {DOCUMENT_TEXT}"),
        status_error(anthropic.AuthenticationError, 401),
        status_error(anthropic.RateLimitError, 429, **{"retry-after": "2"}),
        status_error(anthropic.BadRequestError, 400),
        status_error(anthropic.InternalServerError, 503),
        anthropic.APITimeoutError(HTTP_REQUEST),
        anthropic.APIConnectionError(request=HTTP_REQUEST),
    ]


def cli_outcomes() -> list[CliRun | Exception]:
    return [
        CliRun(cli_stdout(GOOD)),
        CliRun(cli_stdout(f"Here you go: {DOCUMENT_TEXT}")),
        CliRun(f"panic while reading {DOCUMENT_TEXT}"),
        CliRun("", returncode=2, stderr=f"fatal: could not parse {DOCUMENT_TEXT}"),
        CliRun(cli_stdout(DOCUMENT_TEXT, is_error=True)),
        subprocess.TimeoutExpired(["claude", "-p", DOCUMENT_TEXT], 5, output=DOCUMENT_TEXT),
        FileNotFoundError("claude"),
    ]


def classify_anthropic(outcome: Message | Exception) -> None:
    AnthropicClassifier(FakeAnthropic(outcome).as_client()).classify(REQUEST)


def classify_cli(outcome: CliRun | Exception) -> None:
    def raising(argv: list[str], stdin: str, timeout: float) -> subprocess.CompletedProcess[str]:
        assert isinstance(outcome, Exception)
        raise outcome

    ClaudeCliClassifier(raising if isinstance(outcome, Exception) else outcome).classify(REQUEST)


def test_no_adapter_logs_or_prints_document_text_or_the_api_key(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    attempts = [(classify_anthropic, o) for o in anthropic_outcomes()]
    attempts += [(classify_cli, o) for o in cli_outcomes()]  # type: ignore[misc]
    failures = 0
    for classify, outcome in attempts:
        try:
            classify(outcome)
        except LlmError:
            failures += 1
    assert failures == len(attempts) - 2, "one success per adapter, every other attempt fails"
    printed = capsys.readouterr()
    emitted = caplog.text + printed.out + printed.err
    assert not [secret for secret in PRIVATE if secret in emitted]


@pytest.mark.parametrize("outcome", anthropic_outcomes()[1:], ids=lambda o: type(o).__name__)
def test_no_anthropic_error_message_holds_document_text_or_the_api_key(
    outcome: Message | Exception,
) -> None:
    with pytest.raises(LlmError) as caught:
        classify_anthropic(outcome)
    assert not [secret for secret in PRIVATE if secret in str(caught.value)]
    assert FakeAnthropic.api_key not in json.dumps(caught.value.raw_request)


@pytest.mark.parametrize("outcome", cli_outcomes()[1:], ids=lambda o: type(o).__name__)
def test_no_cli_error_message_holds_document_text_not_even_from_stderr(
    outcome: CliRun | Exception,
) -> None:
    with pytest.raises(LlmError) as caught:
        classify_cli(outcome)
    assert not [secret for secret in PRIVATE if secret in str(caught.value)]


@pytest.mark.parametrize("outcome", anthropic_outcomes()[4:], ids=lambda o: type(o).__name__)
def test_a_failed_anthropic_call_still_records_the_request_that_was_sent(
    outcome: Exception,
) -> None:
    with pytest.raises(LlmError) as caught:
        classify_anthropic(outcome)
    sent = caught.value.raw_request
    assert sent is not None and sent["model"] == "claude-haiku-5-5"
    assert DOCUMENT_TEXT in json.dumps(sent, ensure_ascii=False), "the trace may hold the text"
    assert caught.value.raw_response is None and caught.value.usage is None
    assert caught.value.__cause__ is outcome


def test_a_refusal_and_a_cut_off_answer_carry_usage_so_their_cost_is_counted() -> None:
    for outcome, expected in [
        (message("No.", "refusal", tokens_in=77), LlmRefused),
        (message(GOOD, "max_tokens", tokens_in=77), LlmInvalidOutput),
    ]:
        with pytest.raises(expected) as caught:
            classify_anthropic(outcome)
        assert caught.value.usage is not None and caught.value.usage.input_tokens == 77
        assert caught.value.raw_response is not None
        assert caught.value.raw_response["stop_reason"] == outcome.stop_reason


def test_a_complete_answer_is_still_refused_when_the_model_hit_its_token_limit() -> None:
    with pytest.raises(LlmInvalidOutput, match="cut off"):
        classify_anthropic(message(GOOD, "max_tokens"))


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (404, anthropic.NotFoundError, LlmError),
        (422, anthropic.UnprocessableEntityError, LlmError),
        (409, anthropic.ConflictError, LlmError),
        (502, anthropic.InternalServerError, LlmUnavailable),
        (504, anthropic.InternalServerError, LlmUnavailable),
    ],
)
def test_only_server_side_statuses_are_worth_a_retry(
    status: int, kind: type[anthropic.APIStatusError], expected: type[LlmError]
) -> None:
    with pytest.raises(LlmError) as caught:
        classify_anthropic(status_error(kind, status))
    assert type(caught.value) is expected


@pytest.mark.parametrize(
    ("header", "expected"), [("1.5", 1.5), ("0", 0.0), ("", None), ("Wed, 21 Oct", None)]
)
def test_retry_after_is_read_as_seconds_or_ignored(header: str, expected: float | None) -> None:
    with pytest.raises(LlmRateLimited) as caught:
        classify_anthropic(status_error(anthropic.RateLimitError, 429, **{"retry-after": header}))
    assert caught.value.retry_after == expected


def test_a_rate_limit_without_the_header_has_no_retry_after() -> None:
    with pytest.raises(LlmRateLimited) as caught:
        classify_anthropic(status_error(anthropic.RateLimitError, 429))
    assert caught.value.retry_after is None and caught.value.raw_request is not None


def test_the_answer_is_the_first_text_block_whatever_comes_before_it() -> None:
    reply = message(GOOD).model_copy(deep=True)
    thinking = {"type": "thinking", "thinking": "Let me see.", "signature": "sig"}
    with_thinking = Message.model_validate(
        {**reply.to_dict(), "content": [thinking, {"type": "text", "text": GOOD}]}
    )
    assert answer_text(with_thinking) == GOOD
    assert answer_text(message("")) == ""
    response = AnthropicClassifier(FakeAnthropic(with_thinking).as_client()).classify(REQUEST)
    assert [item.token_id for item in response.results] == IDS


@pytest.mark.parametrize(
    ("ticks", "expected_ms"), [([5.0, 5.0], 0), ([5.0, 5.0004], 0), ([1.0, 3.5], 2500)]
)
def test_latency_is_the_time_around_the_call_in_whole_milliseconds(
    ticks: list[float], expected_ms: int
) -> None:
    times = iter(ticks)
    client = FakeAnthropic(message(GOOD)).as_client()
    usage = AnthropicClassifier(client, timer=lambda: next(times)).classify(REQUEST).usage
    assert usage.latency_ms == expected_ms


def test_a_cli_timeout_records_the_request_and_passes_the_configured_limit() -> None:
    seen: list[float] = []

    def slow(argv: list[str], stdin: str, timeout: float) -> subprocess.CompletedProcess[str]:
        seen.append(timeout)
        raise subprocess.TimeoutExpired(argv, timeout)

    with pytest.raises(LlmTimeout) as caught:
        ClaudeCliClassifier(slow, timeout_s=7.5).classify(REQUEST)
    assert seen == [7.5]
    assert caught.value.raw_request is not None and "stdin" in caught.value.raw_request
    with pytest.raises(LlmTimeout):
        ClaudeCliClassifier(slow).classify(REQUEST)
    assert seen == [7.5, 120]


@pytest.mark.parametrize("code", [1, 2, 127, -9])
def test_any_non_zero_exit_is_unavailable_and_names_the_code(code: int) -> None:
    with pytest.raises(LlmUnavailable, match=f"exited with {code}"):
        classify_cli(CliRun(cli_stdout(GOOD), returncode=code))


@pytest.mark.parametrize("error", [FileNotFoundError("claude"), PermissionError("claude")])
def test_a_cli_that_cannot_be_started_is_unavailable(error: OSError) -> None:
    with pytest.raises(LlmUnavailable, match="cannot run the Claude CLI"):
        classify_cli(error)


@pytest.mark.parametrize("stdout", ["", "null", "42", '"text"', "[]", "{", "{}\n{}"])
def test_cli_output_that_is_not_one_json_object_is_invalid_output(stdout: str) -> None:
    with pytest.raises(LlmInvalidOutput):
        classify_cli(CliRun(stdout))


def test_an_error_reported_inside_the_cli_reply_keeps_that_reply() -> None:
    with pytest.raises(LlmUnavailable) as caught:
        classify_cli(CliRun(cli_stdout("Credit balance is too low", is_error=True)))
    assert caught.value.raw_response is not None
    assert caught.value.raw_response["result"] == "Credit balance is too low"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({}, (0, 0, 0)),
        ({"usage": None, "duration_ms": None}, (0, 0, 0)),
        ({"usage": {"input_tokens": 5}}, (5, 0, 0)),
        ({"usage": {"input_tokens": None, "cache_read_input_tokens": 40, "output_tokens": 3}},
         (40, 3, 0)),
        ({"usage": {"input_tokens": 2, "cache_creation_input_tokens": 300,
                    "cache_read_input_tokens": 40, "output_tokens": 9}, "duration_ms": 12.9},
         (342, 9, 12)),
    ],
)  # fmt: skip
def test_cli_usage_adds_cached_input_and_treats_what_is_missing_as_zero(
    reply: dict[str, object], expected: tuple[int, int, int]
) -> None:
    usage = cli_usage(reply)
    assert (usage.input_tokens, usage.output_tokens, usage.latency_ms) == expected


def test_the_structured_answer_wins_over_the_result_text_even_when_it_is_empty() -> None:
    assert json.loads(answer_json({"structured_output": {"a": 1}, "result": "ignored"})) == {"a": 1}
    assert answer_json({"structured_output": {}, "result": GOOD}) == "{}"
    assert answer_json({"structured_output": None, "result": GOOD}) == GOOD
    assert answer_json({}) == "" and answer_json({"result": None}) == ""
    run = CliRun(json.dumps({"is_error": False, "structured_output": {}, "result": GOOD}))
    with pytest.raises(LlmInvalidOutput):
        ClaudeCliClassifier(run).classify(REQUEST)


def test_a_request_is_sent_once_and_never_retried_by_the_adapter_itself() -> None:
    fake = FakeAnthropic(status_error(anthropic.InternalServerError, 500), message(GOOD))
    with pytest.raises(LlmUnavailable):
        AnthropicClassifier(fake.as_client()).classify(REQUEST)
    assert len(fake.messages.calls) == 1, "retries belong to the application's retry budget"
    run = CliRun("not json")
    with pytest.raises(LlmInvalidOutput):
        ClaudeCliClassifier(run).classify(REQUEST)
    assert len(run.calls) == 1


def test_the_same_request_always_produces_the_same_bytes_on_the_wire() -> None:
    def sent(request: ClassificationRequest) -> tuple[str, str]:
        fake = FakeAnthropic(message(GOOD))
        AnthropicClassifier(fake.as_client()).classify(request)
        run = CliRun(cli_stdout(GOOD))
        ClaudeCliClassifier(run).classify(request)
        return json.dumps(fake.messages.calls[0], sort_keys=True), json.dumps(run.calls[0])

    assert sent(REQUEST) == sent(REQUEST.model_copy(deep=True))
