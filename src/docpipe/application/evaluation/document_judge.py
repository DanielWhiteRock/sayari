"""The document judge: one LLM call checks every token of a processed document.

It sees the whole text and every final token, and returns only the mistakes: tokens with
the wrong label or span, tokens that are not entities, rejected tokens that are, and
entities that were never extracted. The score is computed from those mistakes, so every
point lost can be traced to one of them.
"""

import json
from collections.abc import Sequence

from pydantic import ValidationError

from docpipe.application.evaluation.end_to_end import REJECTED, FinalToken
from docpipe.domain.document_judgement import (
    CORRECT_FROM,
    DocumentFindings,
    DocumentJudgement,
    JudgeCounts,
    Problem,
)
from docpipe.domain.enums import Category
from docpipe.domain.errors import LlmInvalidOutput
from docpipe.domain.ports import StructuredLlm

__all__ = ["CORRECT_FROM", "LlmDocumentJudge", "flow_total", "judge_question", "score_findings"]

OPEN, CLOSE = "<document_data>", "</document_data>"
CATEGORIES = [category.value for category in Category]
REASON = {"type": "string", "description": "one short sentence"}
CATEGORY_OR_NULL = {"anyOf": [{"type": "string", "enum": CATEGORIES}, {"type": "null"}]}
DOCUMENT_JUDGE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "wrong": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "problem": {"type": "string", "enum": [item.value for item in Problem]},
                    "correct_category": CATEGORY_OR_NULL,
                    "reason": REASON,
                },
                "required": ["index", "problem", "correct_category", "reason"],
                "additionalProperties": False,
            },
        },
        "missed": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "reason": REASON,
                },
                "required": ["text", "category", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["wrong", "missed"],
    "additionalProperties": False,
}  # fmt: skip


def judge_question(text: str, tokens: Sequence[FinalToken]) -> str:
    """The user turn. Angle brackets are escaped so document text cannot close the data tag."""
    data = {
        "document": text,
        "tokens": [
            {
                "index": index,
                "start": item.char_start,
                "text": item.text,
                "category": item.classification,
            }
            for index, item in enumerate(tokens)
        ],
    }
    body = json.dumps(data, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    return f"Review every token of this document.\n{OPEN}\n{body}\n{CLOSE}"


def score_findings(tokens: Sequence[FinalToken], findings: DocumentFindings) -> JudgeCounts:
    """Counts from the findings. Raises LlmInvalidOutput for a finding on no token."""
    entities = sum(item.classification != REJECTED for item in tokens)
    extra = missed = 0
    seen: set[int] = set()
    for found in findings.wrong:
        if found.index >= len(tokens):
            raise LlmInvalidOutput(f"finding for token index {found.index}, which does not exist")
        if found.index in seen:
            continue  # one token is one mistake, however many findings name it
        seen.add(found.index)
        if tokens[found.index].classification == REJECTED:
            missed += found.problem in (Problem.IS_AN_ENTITY, Problem.WRONG_CATEGORY)
        elif found.problem is not Problem.IS_AN_ENTITY:
            extra += 1
            missed += found.problem is Problem.WRONG_CATEGORY
    return JudgeCounts(
        entities=entities,
        correct=entities - extra,
        extra=extra,
        missed=missed + len(findings.missed),
    )


def flow_total(counts: Sequence[JudgeCounts]) -> JudgeCounts:
    """The whole flow's counts: every document's mistakes added together."""
    return JudgeCounts(
        entities=sum(item.entities for item in counts),
        correct=sum(item.correct for item in counts),
        extra=sum(item.extra for item in counts),
        missed=sum(item.missed for item in counts),
    )


class LlmDocumentJudge:
    def __init__(self, llm: StructuredLlm, prompt: str, model: str) -> None:
        self._llm = llm
        self._prompt = prompt
        self._model = model

    def judge(self, text: str, tokens: Sequence[FinalToken]) -> DocumentJudgement:
        """One call for the whole document. Raises LlmInvalidOutput for an unusable answer."""
        answer = self._llm.ask(
            self._model, self._prompt, judge_question(text, tokens), DOCUMENT_JUDGE_SCHEMA
        )
        try:
            findings = DocumentFindings.model_validate(answer.data)
            counts = score_findings(tokens, findings)
        except ValidationError as error:
            raise LlmInvalidOutput(
                f"document judgement does not match the schema: {error.error_count()} errors",
                usage=answer.usage,
            ) from None
        except LlmInvalidOutput as error:
            raise LlmInvalidOutput(str(error), usage=answer.usage) from None
        return DocumentJudgement(findings=findings, counts=counts, usage=answer.usage)
