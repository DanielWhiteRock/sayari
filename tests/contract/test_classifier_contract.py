"""Rules every Classifier must keep. The stub always runs; real models when RUN_LIVE_LLM=1."""

import json
import os
from pathlib import Path

import pytest

from docpipe.domain.entities import ClassificationResponse, TokenToClassify
from docpipe.domain.enums import Category
from docpipe.domain.ports import Classifier
from docpipe.infrastructure.llm.stub_classifier import StubClassifier
from tests.support.fakes import RecordingSleeper
from tests.support.llm import example_tokens, request_for, token

LIVE = os.environ.get("RUN_LIVE_LLM") == "1"
SEED_PROMPT = json.loads(Path("seeds/prompts.json").read_text(encoding="utf-8"))["prompts"][0]
MODEL = "claude-haiku-5-5"


def build(name: str) -> Classifier:
    if name == "stub":
        return StubClassifier(delay_ms=0, sleeper=RecordingSleeper())
    if not LIVE:
        pytest.skip("set RUN_LIVE_LLM=1 to call a real model")
    if name == "claude_cli":
        from docpipe.infrastructure.llm.claude_cli_classifier import ClaudeCliClassifier, run_cli

        return ClaudeCliClassifier(run_cli)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY is not set")
    import anthropic

    from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier

    return AnthropicClassifier(anthropic.Anthropic(max_retries=0))


@pytest.fixture(params=["stub", "anthropic", "claude_cli"])
def classifier(request: pytest.FixtureRequest) -> Classifier:
    return build(request.param)


def ask(classifier: Classifier, tokens: list[TokenToClassify]) -> ClassificationResponse:
    request = request_for(tokens, model=MODEL)
    return classifier.classify(
        request.model_copy(update={"prompt_template": SEED_PROMPT["template"]})
    )


def test_one_valid_result_per_requested_token(classifier: Classifier) -> None:
    tokens = [*example_tokens(), token("$1,250.00", "MONEY", "The invoice totals $1,250.00.")]
    response = ask(classifier, tokens)
    assert [item.token_id for item in response.results] == [item.token_id for item in tokens]
    for item in response.results:
        assert item.classification in set(Category) and 0.0 <= item.confidence <= 1.0
        assert item.reasoning.strip()


def test_usage_is_non_negative_and_traces_are_json(classifier: Classifier) -> None:
    response = ask(classifier, example_tokens())
    usage = response.usage
    assert usage.input_tokens >= 0 and usage.output_tokens >= 0 and usage.latency_ms >= 0
    assert json.loads(json.dumps(response.raw_request)) == response.raw_request
    assert json.loads(json.dumps(response.raw_response)) == response.raw_response


def test_assignment_example_is_person_company_address(classifier: Classifier) -> None:
    response = ask(classifier, example_tokens())
    assert [item.classification for item in response.results] == [
        Category.PERSON, Category.COMPANY, Category.ADDRESS,
    ]  # fmt: skip


def test_single_token_batch_works(classifier: Classifier) -> None:
    only = [token("Berlin", "GPE", "The delegation flew to Berlin for the talks.")]
    response = ask(classifier, only)
    assert response.results[0].classification is Category.GPE
