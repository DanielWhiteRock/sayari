"""The shape an LLM answer must have, and the check that it covers the tokens asked."""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import anthropic
from pydantic import ValidationError

from docpipe.domain.entities import ClassificationOutput, TokenClassification
from docpipe.domain.errors import LlmInvalidOutput


def output_json_schema() -> dict[str, Any]:
    """JSON Schema for the answer, in the subset structured outputs accept."""
    return anthropic.transform_schema(ClassificationOutput)


def parse_output(text: str) -> ClassificationOutput:
    """Parse the model's JSON text; anything off-schema is invalid output."""
    try:
        return ClassificationOutput.model_validate_json(text)
    except ValidationError as error:
        raise LlmInvalidOutput(
            f"answer does not match the schema: {error.error_count()} errors"
        ) from error


def validate_output(
    raw: ClassificationOutput, requested: Sequence[UUID]
) -> list[TokenClassification]:
    """Exactly one result per requested token, or the whole answer is rejected."""
    by_id = {item.token_id: item for item in raw.results}
    if len(by_id) != len(raw.results):
        raise LlmInvalidOutput("answer repeats a token_id")
    if set(by_id) != set(requested):
        missing, extra = len(set(requested) - set(by_id)), len(set(by_id) - set(requested))
        raise LlmInvalidOutput(f"answer has {missing} missing and {extra} unknown token_ids")
    return [by_id[token_id] for token_id in requested]
