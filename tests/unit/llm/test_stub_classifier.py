"""The offline classifier: deterministic, shaped like a real one, slow only on request."""

import json
from pathlib import Path

import pytest

from docpipe.domain.enums import Category
from docpipe.infrastructure.llm.output_schema import parse_output, validate_output
from docpipe.infrastructure.llm.stub_classifier import StubClassifier
from tests.support.fakes import RecordingSleeper
from tests.support.llm import example_tokens, request_for, token

SEEDS = Path(__file__).resolve().parents[2] / "fixtures" / "seeds"


def stub(delay_ms: int = 0, sleeper: RecordingSleeper | None = None) -> StubClassifier:
    return StubClassifier(delay_ms=delay_ms, sleeper=sleeper or RecordingSleeper())


@pytest.mark.parametrize(
    ("nlp_type", "expected"),
    [
        ("PERSON", Category.PERSON),
        ("ORG", Category.COMPANY),
        ("ADDRESS", Category.ADDRESS),
        ("CARDINAL", Category.CARDINAL),
        ("WORK_OF_ART", Category.WORK_OF_ART),
        ("MISC", Category.UNKNOWN),  # a candidate no model recognised
        ("person", Category.UNKNOWN),
        ("", Category.UNKNOWN),
    ],
)
def test_the_stub_labels_a_token_from_its_nlp_type_alone(nlp_type: str, expected: Category) -> None:
    asked = token("Whatever", nlp_type, "The context says it is a river.")
    (result,) = stub().classify(request_for([asked])).results
    assert (result.token_id, result.classification) == (asked.token_id, expected)
    assert result.reasoning.strip()


def test_the_stubs_confidence_clears_every_tier_of_the_seeded_ladder() -> None:
    """Otherwise an offline run would escalate every token to the top and end in review."""
    tiers = json.loads((SEEDS / "escalation_tiers.json").read_text())["tiers"]
    thresholds = [tier["accept_threshold"] for tier in tiers if tier["level"] > 0]
    result = stub().classify(request_for(example_tokens())).results[0]
    assert thresholds and all(result.confidence >= threshold for threshold in thresholds)


@pytest.mark.parametrize(("delay_ms", "slept"), [(0, []), (250, [0.25]), (1500, [1.5])])
def test_the_stub_waits_once_per_call_for_the_configured_delay(
    delay_ms: int, slept: list[float]
) -> None:
    sleeper = RecordingSleeper()
    response = stub(delay_ms, sleeper).classify(request_for(example_tokens()))
    assert sleeper.slept == slept
    assert response.usage.latency_ms == delay_ms


def test_the_stubs_usage_grows_with_the_size_of_the_request() -> None:
    small = stub().classify(request_for(example_tokens()[:1])).usage
    large = stub().classify(request_for(example_tokens() * 5)).usage
    assert 0 < small.input_tokens < large.input_tokens
    assert 0 < small.output_tokens < large.output_tokens


def test_the_stubs_raw_response_is_an_answer_a_real_model_could_have_given() -> None:
    tokens = example_tokens()
    response = stub().classify(request_for(tokens, model="stub-model"))
    parsed = parse_output(json.dumps(response.raw_response))
    assert validate_output(parsed, [item.token_id for item in tokens]) == response.results
    assert response.raw_request["model"] == "stub-model"


def test_the_stub_gives_the_same_answer_for_the_same_request() -> None:
    request = request_for(example_tokens())
    assert stub().classify(request) == stub(delay_ms=0).classify(request)
