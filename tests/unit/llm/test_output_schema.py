"""An LLM answer is accepted only if it covers exactly the tokens that were asked."""

from collections.abc import Callable
from uuid import uuid4

import pytest

from docpipe.domain.entities import ClassificationOutput
from docpipe.domain.errors import LlmInvalidOutput
from docpipe.infrastructure.llm.output_schema import (
    output_json_schema,
    parse_output,
    validate_output,
)
from tests.support.llm import as_json, output_for

REQUESTED = [uuid4(), uuid4(), uuid4()]
GOOD = output_for(REQUESTED)
Mutation = Callable[[ClassificationOutput], ClassificationOutput]


def drop_one(output: ClassificationOutput) -> ClassificationOutput:
    return ClassificationOutput(results=output.results[1:])


def duplicate_one(output: ClassificationOutput) -> ClassificationOutput:
    return ClassificationOutput(results=[*output.results, output.results[0]])


def add_unknown_id(output: ClassificationOutput) -> ClassificationOutput:
    return ClassificationOutput(results=[*output.results, output_for([uuid4()]).results[0]])


def swap_one(output: ClassificationOutput) -> ClassificationOutput:
    return ClassificationOutput(results=[*output.results[1:], output_for([uuid4()]).results[0]])


def test_matching_ids_are_accepted_in_requested_order() -> None:
    shuffled = ClassificationOutput(results=list(reversed(GOOD.results)))
    assert [item.token_id for item in validate_output(shuffled, REQUESTED)] == REQUESTED


@pytest.mark.parametrize("mutate", [drop_one, duplicate_one, add_unknown_id, swap_one])
def test_wrong_token_ids_reject_the_whole_response(mutate: Mutation) -> None:
    with pytest.raises(LlmInvalidOutput):
        validate_output(mutate(GOOD), REQUESTED)


def test_empty_answer_for_a_non_empty_request_is_rejected() -> None:
    with pytest.raises(LlmInvalidOutput):
        validate_output(ClassificationOutput(results=[]), REQUESTED)


def test_parse_output_accepts_valid_json() -> None:
    assert parse_output(as_json(GOOD)) == GOOD


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        '{"results": [{"token_id": "x"}]}',
        '{"results": "none"}',
        as_json(GOOD).replace("0.9", "1.7"),
        as_json(GOOD).replace("PERSON", "ROBOT"),
        as_json(GOOD)[:-10],
    ],
)
def test_parse_output_rejects_anything_off_schema(text: str) -> None:
    with pytest.raises(LlmInvalidOutput):
        parse_output(text)


def test_json_schema_lists_every_category_and_required_field() -> None:
    schema = output_json_schema()
    flat = str(schema)
    assert schema["type"] == "object" and "results" in schema["properties"]
    assert all(name in flat for name in ["COMPANY", "ADDRESS", "UNKNOWN", "token_id", "reasoning"])
