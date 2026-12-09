"""Types shared by the evaluation scorers, the judge, the gate and the report."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field

from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import LlmUsage, TokenClassification, TokenToClassify
from docpipe.domain.enums import Category

Kind = Literal["prompt", "ruleset", "ladder"]


class ScoreResult(Frozen):
    name: str
    value: float
    threshold: float | None
    passed: bool
    details: dict[str, object]


class Thresholds(Frozen):
    """The bar a draft must reach. Kept in a JSON file so that changing it is a code review."""

    extraction_f1: float = Field(ge=0, le=1)
    classification_accuracy: float = Field(ge=0, le=1)
    high_band_precision: float = Field(ge=0, le=1)
    judge_min_agreement: float = Field(ge=0, le=1)
    judge_min_pass_rate: float = Field(ge=0, le=1)
    judge_max_cases: int = Field(default=60, ge=1)  # one LLM call per judged case


class ClassificationOutcome(Frozen):
    """What the ladder did with one golden classification case."""

    case: GoldenCase
    token: TokenToClassify
    expected: Category
    result: TokenClassification | None  # the last answer a model gave, if any
    predicted: Category  # UNKNOWN when no tier accepted an answer
    tier: int

    @property
    def correct(self) -> bool:
        return self.predicted is self.expected


class JudgeVerdict(Frozen):
    passed: bool
    score: int = Field(ge=1, le=5)
    rationale: str


class Judgement(Frozen):
    verdict: JudgeVerdict
    usage: LlmUsage


class EvalReport(Frozen):
    id: UUID
    created_at: datetime
    kind: Kind
    version: str
    provider: str
    dataset: str
    versions: dict[str, object]
    golden_size: int
    golden_fingerprint: str
    scores: list[ScoreResult]
    judge_agreement: float | None
    judge_counted: bool
    judge_verdicts: list[dict[str, object]]
    cost: LlmUsage
    failures: list[dict[str, object]]
    passed: bool
    reasons: list[str]
    activated: bool
