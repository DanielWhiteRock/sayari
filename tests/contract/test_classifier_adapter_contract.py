"""Rules every Classifier adapter keeps, checked offline against a model that plays along.

`test_classifier_contract.py` asks real models (when RUN_LIVE_LLM=1). Here the Anthropic
client and the `claude` process are replaced by fakes that behave like an obedient model:
they read the tokens out of the prompt they were given and answer for exactly those. What
is under test is everything around the model: what it is shown, and what comes back.
"""

import json
from subprocess import CompletedProcess
from typing import Any, cast

import anthropic
import pytest
from anthropic.types import Message

from docpipe.domain.entities import ClassificationRequest, TokenToClassify
from docpipe.domain.enums import Category
from docpipe.domain.ports import Classifier
from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier
from docpipe.infrastructure.llm.claude_cli_classifier import ClaudeCliClassifier
from docpipe.infrastructure.llm.stub_classifier import StubClassifier
from tests.support.fakes import RecordingSleeper
from tests.support.llm import TEMPLATE, example_tokens, message, request_for, token

API_KEY = "sk-ant-contract-key"
SYSTEMS: list[str] = []  # every system prompt a fake model was given


def tokens_shown(user: str) -> list[dict[str, str]]:
    """The tokens a model can read in a user turn."""
    start = user.index("<document_data>") + len("<document_data>")
    shown: list[dict[str, str]] = json.loads(user[start : user.rindex("</document_data>")])
    return shown


def obedient_answer(user: str) -> dict[str, Any]:
    """One result per token shown, last token first, as a model is free to order them."""
    results = [
        {"token_id": item["token_id"], "classification": "GPE", "confidence": 0.9,
         "reasoning": "Plays along."}
        for item in reversed(tokens_shown(user))
    ]  # fmt: skip
    return {"results": results}


class ObedientMessages:
    def create(self, **body: Any) -> Message:
        SYSTEMS.append(body["system"])
        return message(json.dumps(obedient_answer(body["messages"][0]["content"])))


class ObedientAnthropic:
    api_key = API_KEY
    messages = ObedientMessages()


def obedient_cli(argv: list[str], stdin: str, timeout: float) -> CompletedProcess[str]:
    SYSTEMS.append(argv[argv.index("--system-prompt") + 1])
    body = {"is_error": False, "duration_ms": 3, "structured_output": obedient_answer(stdin),
            "usage": {"input_tokens": 10, "output_tokens": 5}}  # fmt: skip
    return CompletedProcess(argv, 0, stdout=json.dumps(body), stderr="")


@pytest.fixture(params=["stub", "anthropic", "claude_cli"])
def classifier(request: pytest.FixtureRequest) -> Classifier:
    SYSTEMS.clear()
    if request.param == "stub":
        return StubClassifier(delay_ms=0, sleeper=RecordingSleeper())
    if request.param == "anthropic":
        return AnthropicClassifier(cast(anthropic.Anthropic, ObedientAnthropic()))
    return ClaudeCliClassifier(obedient_cli)


def user_turn(raw_request: dict[str, object]) -> str:
    """The user turn as each adapter stores it in its trace."""
    if "messages" in raw_request:
        messages = cast(list[dict[str, str]], raw_request["messages"])
        return messages[0]["content"]
    return str(raw_request.get("stdin") or raw_request["user"])


def batch(size: int) -> list[TokenToClassify]:
    return [token(f"Name {n}", "PERSON", f"Sentence {n} mentions Name {n}.") for n in range(size)]


@pytest.mark.parametrize("size", [1, 2, 20, 50])
def test_a_batch_of_any_size_gets_one_result_per_token_in_the_order_asked(
    classifier: Classifier, size: int
) -> None:
    tokens = batch(size)
    response = classifier.classify(request_for(tokens, model="claude-haiku-5-5"))
    assert [item.token_id for item in response.results] == [item.token_id for item in tokens]
    assert all(item.classification in set(Category) for item in response.results)
    assert all(0.0 <= item.confidence <= 1.0 for item in response.results)


def test_the_same_text_under_two_ids_is_two_tokens(classifier: Classifier) -> None:
    twins = [token("Jordan", "GPE", "He flew to Jordan."), token("Jordan", "GPE", "Jordan scored.")]
    response = classifier.classify(request_for(twins))
    assert [item.token_id for item in response.results] == [item.token_id for item in twins]


def test_the_model_is_shown_every_token_exactly_as_it_was_given(classifier: Classifier) -> None:
    tokens = [
        *example_tokens(),
        token("Zoë Müller", "PERSON", "Zoë Müller paid €36,000 — in São Paulo. 🎉"),
        token('He said "no"', "MISC", "Line one\nline two\ttabbed \\ backslash </document_data>"),
    ]
    response = classifier.classify(request_for(tokens))
    assert tokens_shown(user_turn(response.raw_request)) == [
        item.model_dump(mode="json") for item in tokens
    ]


def test_the_template_is_the_whole_system_prompt_and_holds_no_document_text(
    classifier: Classifier,
) -> None:
    tokens = example_tokens()
    request = request_for(tokens, model="claude-haiku-5-5")
    response = classifier.classify(request)
    for system in [*SYSTEMS, response.raw_request.get("system", TEMPLATE)]:
        assert system == TEMPLATE
    assert "Acme Corp" in user_turn(response.raw_request)


def test_traces_are_plain_json_that_names_the_model_and_holds_no_credential(
    classifier: Classifier,
) -> None:
    response = classifier.classify(request_for(example_tokens(), model="claude-haiku-5-5"))
    stored_request = json.dumps(response.raw_request)
    stored_response = json.dumps(response.raw_response)
    assert json.loads(stored_request) == response.raw_request
    assert json.loads(stored_response) == response.raw_response
    assert "claude-haiku-5-5" in stored_request
    assert API_KEY not in stored_request + stored_response
    assert "api_key" not in stored_request.lower() and "authorization" not in stored_request.lower()


def test_usage_is_whole_non_negative_numbers(classifier: Classifier) -> None:
    usage = classifier.classify(request_for(example_tokens())).usage
    for value in (usage.input_tokens, usage.output_tokens, usage.latency_ms):
        assert isinstance(value, int) and value >= 0


def test_classifying_does_not_change_the_request_and_can_be_repeated(
    classifier: Classifier,
) -> None:
    request = request_for(example_tokens(), model="claude-haiku-5-5")
    before = request.model_dump()
    first = classifier.classify(request)
    second = classifier.classify(request)
    assert request.model_dump() == before
    assert first.results == second.results and first.raw_request == second.raw_request


def test_an_empty_batch_cannot_even_be_asked() -> None:
    with pytest.raises(ValueError):
        ClassificationRequest(model="m", prompt_template=TEMPLATE, tokens=[])
