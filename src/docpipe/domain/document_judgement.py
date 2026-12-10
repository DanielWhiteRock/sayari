"""What the document judge found in a processed document, and the score that follows."""

from enum import StrEnum

from pydantic import Field

from docpipe.domain.base import Frozen
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import Category


class Problem(StrEnum):
    WRONG_CATEGORY = "wrong_category"  # an entity with the wrong label
    NOT_AN_ENTITY = "not_an_entity"  # a labelled token that names nothing
    WRONG_SPAN = "wrong_span"  # part of a name, or extra words; the right span is missed
    IS_AN_ENTITY = "is_an_entity"  # a token rejected as NOT_ENTITY that is an entity


class TokenFinding(Frozen):
    index: int = Field(ge=0)
    problem: Problem
    correct_category: Category | None
    reason: str


class MissedEntity(Frozen):
    text: str = Field(min_length=1)
    category: Category
    reason: str


class DocumentFindings(Frozen):
    wrong: list[TokenFinding]
    missed: list[MissedEntity]


class JudgeCounts(Frozen):
    """Strict counts: a wrong label is one extra and one missed, as in the golden scorer."""

    entities: int = Field(ge=0)  # tokens the pipeline labelled as entities
    correct: int = Field(ge=0)
    extra: int = Field(ge=0)
    missed: int = Field(ge=0)

    @property
    def score(self) -> float:
        """F1 of correct entities; 1.0 when there was nothing to find and nothing found."""
        denominator = 2 * self.correct + self.extra + self.missed
        return 1.0 if denominator == 0 else 2 * self.correct / denominator

    def is_correct(self, correct_from: float) -> bool:
        """Correct when the score reaches the threshold (JUDGE_CORRECT_FROM, default 0.9)."""
        return self.score >= correct_from


class DocumentJudgement(Frozen):
    findings: DocumentFindings
    counts: JudgeCounts
    usage: LlmUsage
