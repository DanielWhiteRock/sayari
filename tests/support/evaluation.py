"""Builders for evaluation tests."""

from uuid import UUID, uuid4

from docpipe.application.evaluation.models import ClassificationOutcome, ScoreResult
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import ExtractedEntity, TokenClassification, TokenToClassify
from docpipe.domain.enums import Category, NlpConfidence, Stage

WORDS = ["Alpha", "Bravo", "Carol", "Delta", "Echoe", "Fredy", "Golfo", "Hotel", "India", "Julia"]
TEXT = " ".join(WORDS)


def entity(
    position: int, nlp_type: str = "PERSON", band: NlpConfidence = NlpConfidence.LOW
) -> ExtractedEntity:
    start = position * 6
    return ExtractedEntity(
        text=TEXT[start : start + 5], nlp_entity_type=nlp_type, char_start=start,
        char_end=start + 5, page_number=1, sentence_number=1, nlp_confidence=band,
    )  # fmt: skip


def extraction_case(positions: range | list[int], nlp_type: str = "PERSON") -> GoldenCase:
    entities = [
        {"text": TEXT[p * 6 : p * 6 + 5], "type": nlp_type, "char_start": p * 6,
         "char_end": p * 6 + 5}
        for p in positions
    ]  # fmt: skip
    return GoldenCase(
        id=uuid4(), dataset="default", target_stage=Stage.EXTRACTION, text=TEXT,
        expected={"entities": entities},
    )  # fmt: skip


def classification_case(token: str, nlp_type: str, expected: str, text: str = "") -> GoldenCase:
    return GoldenCase(
        id=uuid4(), dataset="default", target_stage=Stage.CLASSIFICATION,
        text=text or f"{token} signed the agreement.",
        expected={"token": token, "nlp_entity_type": nlp_type, "classification": expected},
    )  # fmt: skip


def outcome(
    expected: str, predicted: str | None, tier: int = 1, confidence: float = 0.9
) -> ClassificationOutcome:
    case = classification_case("Acme", "ORG", expected)
    token_id: UUID = uuid4()
    token = TokenToClassify(token_id=token_id, text="Acme", nlp_entity_type="ORG", context="ctx")
    result = None
    if predicted is not None:
        result = TokenClassification(
            token_id=token_id, classification=Category(predicted), confidence=confidence,
            reasoning="because",
        )  # fmt: skip
    return ClassificationOutcome(
        case=case, token=token, expected=Category(expected), result=result,
        predicted=Category(predicted) if predicted else Category.UNKNOWN, tier=tier,
    )  # fmt: skip


def score(name: str, value: float, threshold: float | None) -> ScoreResult:
    passed = threshold is None or value >= threshold
    return ScoreResult(name=name, value=value, threshold=threshold, passed=passed, details={})
