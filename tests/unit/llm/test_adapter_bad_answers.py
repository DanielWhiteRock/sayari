"""Every way a model's answer can be wrong, sent through both classifier adapters.

An answer is used only if it is JSON of the agreed shape with exactly one result per
token asked. Anything else is `LlmInvalidOutput` carrying what was exchanged, so the
retry logic can count it and the trace can show it. The answer text itself never goes
into the error message, because messages are logged and document text must not be.
"""

import json
from collections.abc import Callable
from subprocess import CompletedProcess
from typing import Any
from uuid import uuid4

import pytest

from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
from docpipe.domain.enums import Category
from docpipe.domain.errors import LlmInvalidOutput
from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier
from docpipe.infrastructure.llm.claude_cli_classifier import ClaudeCliClassifier
from tests.support.llm import FakeAnthropic, example_tokens, message, request_for

TOKENS = example_tokens()
IDS = [str(item.token_id) for item in TOKENS]
REQUEST = request_for(TOKENS, model="claude-haiku-5-5")
SECRET_WORD = "Zanzibar-7731"  # stands for document text echoed back by the model
Answer = dict[str, Any]
Ask = Callable[[str], ClassificationResponse]


def result(token_id: str, **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "token_id": token_id,
        "classification": "PERSON",
        "confidence": 0.9,
        "reasoning": f"Mentions {SECRET_WORD}.",
    }
    return {**base, **changes}


def answer(*results: dict[str, object]) -> str:
    return json.dumps({"results": list(results)})


def good() -> list[dict[str, object]]:
    return [result(item) for item in IDS]


class CliRun:
    """A fake `claude` process: prints a result object around the given answer."""

    def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.calls: list[tuple[list[str], str, float]] = []

    def __call__(self, argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
        self.calls.append((argv, stdin, timeout))
        return CompletedProcess(argv, self.returncode, stdout=self.stdout, stderr=self.stderr)


def cli_stdout(text: str, structured: bool = False, **extra: object) -> str:
    """The CLI's JSON reply with the answer as plain result text, or as structured output."""
    body: dict[str, object] = {
        "is_error": False,
        "duration_ms": 800,
        "usage": {"input_tokens": 120, "output_tokens": 45},
        **extra,
    }
    if structured:
        body["structured_output"] = json.loads(text)
    else:
        body["result"] = text
    return json.dumps(body)


def ask_anthropic(text: str, request: ClassificationRequest = REQUEST) -> ClassificationResponse:
    return AnthropicClassifier(FakeAnthropic(message(text)).as_client()).classify(request)


def ask_cli(text: str, request: ClassificationRequest = REQUEST) -> ClassificationResponse:
    return ClaudeCliClassifier(CliRun(cli_stdout(text))).classify(request)


def ask_cli_structured(text: str) -> ClassificationResponse:
    return ClaudeCliClassifier(CliRun(cli_stdout(text, structured=True))).classify(REQUEST)


ADAPTERS = [ask_anthropic, ask_cli]
BAD_SHAPES = {
    "empty": "",
    "prose": f"Sure! {SECRET_WORD} is a person.",
    "markdown fence": "```json\n" + answer(*good()) + "\n```",
    "cut off": answer(*good())[:-25],
    "trailing prose": answer(*good()) + f"\nHope that helps with {SECRET_WORD}!",
    "top-level list": json.dumps(good()),
    "results not a list": json.dumps({"results": "none"}),
    "wrong key": json.dumps({"answers": good()}),
    "extra top-level key": json.dumps({"results": good(), "notes": SECRET_WORD}),
    "null": "null",
}
BAD_RESULTS = {
    "unknown category": result(IDS[0], classification="ROBOT"),
    "lower-case category": result(IDS[0], classification="person"),
    "category missing": {k: v for k, v in result(IDS[0]).items() if k != "classification"},
    "confidence above one": result(IDS[0], confidence=1.01),
    "confidence below zero": result(IDS[0], confidence=-0.01),
    "confidence as a word": result(IDS[0], confidence="high"),
    "confidence null": result(IDS[0], confidence=None),
    "reasoning missing": {k: v for k, v in result(IDS[0]).items() if k != "reasoning"},
    "reasoning null": result(IDS[0], reasoning=None),
    "extra field": result(IDS[0], note=SECRET_WORD),
    "token id not a uuid": result("token-1"),
    "token id null": {**result(IDS[0]), "token_id": None},
}
BAD_COVERAGE = {
    "one missing": good()[:2],
    "none": [],
    "one repeated in place of another": [*good()[:2], good()[0]],
    "one repeated on top": [*good(), good()[1]],
    "one unknown on top": [*good(), result(str(uuid4()))],
    "one swapped for an unknown": [*good()[:2], result(str(uuid4()))],
    "same id with two labels": [*good()[:2], result(IDS[1], classification="COMPANY")],
}


def rejected(ask: Ask, text: str) -> LlmInvalidOutput:
    with pytest.raises(LlmInvalidOutput) as caught:
        ask(text)
    return caught.value


@pytest.mark.parametrize("ask", ADAPTERS, ids=["anthropic", "cli"])
@pytest.mark.parametrize("name", BAD_SHAPES)
def test_an_answer_that_is_not_the_agreed_json_object_is_invalid_output(
    ask: Ask, name: str
) -> None:
    rejected(ask, BAD_SHAPES[name])


@pytest.mark.parametrize("ask", ADAPTERS, ids=["anthropic", "cli"])
@pytest.mark.parametrize("name", BAD_RESULTS)
def test_one_malformed_result_rejects_the_whole_answer(ask: Ask, name: str) -> None:
    rejected(ask, answer(BAD_RESULTS[name], *good()[1:]))


@pytest.mark.parametrize("ask", [*ADAPTERS, ask_cli_structured], ids=["anthropic", "cli", "cli-so"])
@pytest.mark.parametrize("name", BAD_COVERAGE)
def test_an_answer_that_does_not_cover_exactly_the_tokens_asked_is_rejected(
    ask: Ask, name: str
) -> None:
    error = rejected(ask, answer(*BAD_COVERAGE[name]))
    assert "token_id" in str(error)


@pytest.mark.parametrize("ask", ADAPTERS, ids=["anthropic", "cli"])
@pytest.mark.parametrize("text", [*BAD_SHAPES.values(), answer(BAD_RESULTS["extra field"])])
def test_the_error_keeps_the_exchange_for_the_trace_but_not_in_its_message(
    ask: Ask, text: str
) -> None:
    error = rejected(ask, text)
    assert SECRET_WORD not in str(error), "the message is logged; the model's text is not"
    assert error.raw_request is not None and error.raw_response is not None
    assert error.usage is not None
    assert (error.usage.input_tokens, error.usage.output_tokens) == (120, 45)
    if SECRET_WORD in text:
        assert SECRET_WORD in json.dumps(error.raw_response), "the trace shows what came back"


@pytest.mark.parametrize("ask", [*ADAPTERS, ask_cli_structured], ids=["anthropic", "cli", "cli-so"])
def test_results_come_back_in_the_order_asked_whatever_order_the_model_used(ask: Ask) -> None:
    labels = ["PERSON", "COMPANY", "ADDRESS"]
    shuffled = [result(IDS[i], classification=labels[i]) for i in (2, 0, 1)]
    response = ask(answer(*shuffled))
    assert [str(item.token_id) for item in response.results] == IDS
    assert [item.classification.value for item in response.results] == labels


@pytest.mark.parametrize("ask", ADAPTERS, ids=["anthropic", "cli"])
@pytest.mark.parametrize("confidence", [0, 0.0, 1, 1.0, 0.5])
def test_confidence_at_either_end_of_the_scale_is_accepted(ask: Ask, confidence: float) -> None:
    response = ask(answer(*[result(item, confidence=confidence) for item in IDS]))
    assert {item.confidence for item in response.results} == {float(confidence)}


@pytest.mark.parametrize("ask", ADAPTERS, ids=["anthropic", "cli"])
def test_every_category_of_the_pipeline_is_an_acceptable_answer(ask: Ask) -> None:
    for category in Category:
        response = ask(answer(*[result(item, classification=category.value) for item in IDS]))
        assert {item.classification for item in response.results} == {category}


@pytest.mark.parametrize("ask", ADAPTERS, ids=["anthropic", "cli"])
def test_an_answer_for_another_batch_is_rejected_even_if_well_formed(ask: Ask) -> None:
    others = [result(str(uuid4())) for _ in IDS]
    assert "3 missing and 3 unknown" in str(rejected(ask, answer(*others)))


def test_a_single_token_request_accepts_one_result_and_rejects_two() -> None:
    only = request_for(TOKENS[:1], model="m")
    for ask in (ask_anthropic, ask_cli):
        assert len(ask(answer(result(IDS[0])), only).results) == 1
        with pytest.raises(LlmInvalidOutput):
            ask(answer(result(IDS[0]), result(IDS[1])), only)
