"""Building the evaluation report and the port that stores it."""

import hashlib
import json
from collections.abc import Sequence
from typing import Protocol

from docpipe.application.evaluation.models import ClassificationOutcome, EvalReport, JudgeVerdict
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.golden import extraction_expectation


class ReportStore(Protocol):
    def save(self, report: EvalReport) -> None: ...
    def baseline(self) -> EvalReport | None: ...


def golden_fingerprint(cases: Sequence[GoldenCase]) -> str:
    """SHA-256 of the sorted case ids and expected values: changes when the set changes."""
    items = sorted((str(case.id), case.expected) for case in cases)
    encoded = json.dumps(items, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def extraction_failures(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]]
) -> list[dict[str, object]]:
    """Every case where what was found differs from what was expected, with both sides."""
    failures: list[dict[str, object]] = []
    for case, found in zip(cases, outputs, strict=True):
        expected = sorted(
            (item.char_start, item.char_end, item.type, item.text)
            for item in extraction_expectation(case).entities
        )
        got = sorted(
            (item.char_start, item.char_end, item.nlp_entity_type, item.text) for item in found
        )
        if expected != got:
            failures.append(
                {
                    "stage": "extraction",
                    "case_id": str(case.id),
                    "text": case.text,
                    "expected": [list(item) for item in expected],
                    "found": [list(item) for item in got],
                }
            )
    return failures


def classification_failures(outcomes: Sequence[ClassificationOutcome]) -> list[dict[str, object]]:
    return [
        {
            "stage": "classification",
            "case_id": str(item.case.id),
            "text": item.case.text,
            "token": item.token.text,
            "context": item.token.context,
            "expected": item.expected.value,
            "predicted": item.predicted.value,
            "tier": item.tier,
            "confidence": item.result.confidence if item.result else None,
            "reasoning": item.result.reasoning if item.result else None,
        }
        for item in outcomes
        if not item.correct
    ]


def verdict_rows(
    judged: Sequence[tuple[ClassificationOutcome, JudgeVerdict]],
) -> list[dict[str, object]]:
    return [
        {
            "case_id": str(outcome.case.id),
            "token": outcome.token.text,
            "expected": outcome.expected.value,
            "predicted": outcome.predicted.value,
            **verdict.model_dump(),
        }
        for outcome, verdict in judged
    ]
