"""The LLM judge: does the reasoning support the label, given the context."""

import json
from collections.abc import Sequence
from typing import Protocol

from pydantic import ValidationError

from docpipe.domain.config_models import PromptVersion
from docpipe.domain.entities import LlmUsage, TokenClassification, TokenToClassify
from docpipe.domain.enums import Category
from docpipe.domain.errors import LlmInvalidOutput
from docpipe.domain.evaluation import ClassificationOutcome, Judgement, JudgeVerdict
from docpipe.domain.ports import StructuredLlm

OPEN, CLOSE = "<document_data>", "</document_data>"
VERDICT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer", "description": "1 (wrong or unsupported) to 5"},
        "rationale": {"type": "string"},
    },
    "required": ["passed", "score", "rationale"],
    "additionalProperties": False,
}


class Judge(Protocol):
    def judge(self, token: TokenToClassify, result: TokenClassification) -> Judgement: ...


def judge_question(token: TokenToClassify, result: TokenClassification) -> str:
    """The user turn. Angle brackets are escaped so document text cannot close the data tag."""
    data = {
        "token": token.text,
        "nlp_entity_type": token.nlp_entity_type,
        "context": token.context,
        "assigned_category": result.classification.value,
        "reasoning": result.reasoning,
    }
    body = json.dumps(data, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    return f"Review this classification.\n{OPEN}\n{body}\n{CLOSE}"


class LlmJudge:
    def __init__(self, llm: StructuredLlm, prompt: PromptVersion, model: str) -> None:
        self._llm = llm
        self._prompt = prompt
        self._model = model

    def judge(self, token: TokenToClassify, result: TokenClassification) -> Judgement:
        """One verdict. Raises LlmInvalidOutput if the answer does not fit the verdict."""
        answer = self._llm.ask(
            self._model, self._prompt.template, judge_question(token, result), VERDICT_SCHEMA
        )
        try:
            verdict = JudgeVerdict.model_validate(answer.data, strict=True)
        except ValidationError as error:
            raise LlmInvalidOutput(
                f"judge verdict does not match the schema: {error.error_count()} errors",
                usage=answer.usage,
            ) from None
        return Judgement(verdict=verdict, usage=answer.usage)


class StubJudge:
    """Offline stand-in: accepts every label except UNKNOWN. Makes no call."""

    def judge(self, token: TokenToClassify, result: TokenClassification) -> Judgement:
        passed = result.classification is not Category.UNKNOWN
        verdict = JudgeVerdict(passed=passed, score=4 if passed else 1, rationale="Stub judge.")
        return Judgement(
            verdict=verdict, usage=LlmUsage(input_tokens=0, output_tokens=0, latency_ms=0)
        )


def judge_sample(
    outcomes: Sequence[ClassificationOutcome], limit: int
) -> list[ClassificationOutcome]:
    """The answered cases a judge looks at: at most `limit`, the same ones on every run.

    A judge call costs one LLM request per case, so a large golden set is sampled. Case ids
    are hashes, so taking the lowest ids is an arbitrary but repeatable choice.
    """
    answered = [item for item in outcomes if item.result is not None]
    return sorted(answered, key=lambda item: str(item.case.id))[:limit]


def judge_agreement(
    judged: Sequence[tuple[ClassificationOutcome, JudgeVerdict]],
) -> float | None:
    """How often the judge's pass or fail matches whether the label equals the golden label."""
    if not judged:
        return None
    agreeing = sum(verdict.passed == outcome.correct for outcome, verdict in judged)
    return agreeing / len(judged)
