"""Build the two parts of a classification prompt: fixed instructions, then document data."""

import json
from collections.abc import Sequence

from docpipe.domain.base import Frozen
from docpipe.domain.entities import TokenToClassify

OPEN, CLOSE = "<document_data>", "</document_data>"


class RenderedPrompt(Frozen):
    system: str
    user: str


def tokens_json(tokens: Sequence[TokenToClassify]) -> str:
    """The tokens as JSON. Angle brackets are escaped so text cannot close the data tag."""
    items = [token.model_dump(mode="json") for token in tokens]
    return json.dumps(items, ensure_ascii=False, indent=1).replace("<", "\\u003c")


def render_prompt(template: str, tokens: Sequence[TokenToClassify]) -> RenderedPrompt:
    """The template is the system prompt, unchanged; document text only enters the user turn."""
    user = (
        f"Classify these {len(tokens)} tokens. Return exactly {len(tokens)} results, "
        f"one per token_id.\n{OPEN}\n{tokens_json(tokens)}\n{CLOSE}"
    )
    return RenderedPrompt(system=template, user=user)
