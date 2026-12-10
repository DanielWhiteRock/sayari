"""Deterministic scorers: the same inputs always give the same numbers."""

from collections import Counter
from collections.abc import Sequence

from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import ExtractedEntity, LlmUsage
from docpipe.domain.enums import NlpConfidence
from docpipe.domain.evaluation import ClassificationOutcome, ScoreResult
from docpipe.domain.golden import ExpectedEntity, extraction_expectation


def ratio(part: int, whole: int, empty: float = 0.0) -> float:
    return part / whole if whole else empty


def f1_of(true_pos: int, false_pos: int, false_neg: int) -> tuple[float, float, float]:
    """Precision, recall and F1. With nothing expected and nothing found, all three are 1."""
    if true_pos + false_pos + false_neg == 0:
        return 1.0, 1.0, 1.0
    precision = ratio(true_pos, true_pos + false_pos)
    recall = ratio(true_pos, true_pos + false_neg)
    return precision, recall, ratio(2 * true_pos, 2 * true_pos + false_pos + false_neg)


class CaseMatch:
    """One case's finds matched against what was expected.

    A find is a hit when it has the exact span of a required entity; whether its
    NLP label is also an accepted one is recorded apart, because the label is
    settled later by classification. Finds on or overlapping an optional
    entity, and finds of a type the case does not annotate, are left out.
    """

    def __init__(self, case: GoldenCase, found: Sequence[ExtractedEntity]) -> None:
        expectation = extraction_expectation(case)
        self._coarse = expectation.coarse
        by_span = {(item.char_start, item.char_end): item for item in expectation.entities}
        optional = [item for item in expectation.entities if item.optional]
        self.hits: list[tuple[ExpectedEntity, ExtractedEntity]] = []
        self.extra: list[ExtractedEntity] = []
        claimed: set[int] = set()
        for entity in found:
            target = by_span.get((entity.char_start, entity.char_end))
            if target is not None:
                if not target.optional and id(target) not in claimed:
                    claimed.add(id(target))  # the same span found twice is one hit
                    self.hits.append((target, entity))
            elif expectation.in_scope(entity.nlp_entity_type) and not any(
                overlaps(entity, item) for item in optional
            ):
                self.extra.append(entity)
        hit = {id(target) for target, _ in self.hits}
        self.missed = [
            item for item in expectation.entities if not item.optional and id(item) not in hit
        ]

    def type_agrees(self, target: ExpectedEntity, entity: ExtractedEntity) -> bool:
        return target.accepts(entity.nlp_entity_type, self._coarse)


def overlaps(entity: ExtractedEntity, expected: ExpectedEntity) -> bool:
    return entity.char_start < expected.char_end and expected.char_start < entity.char_end


def matched(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]]
) -> list[CaseMatch]:
    if len(cases) != len(outputs):
        raise ValueError("extraction scoring needs one output per case")
    return [CaseMatch(case, found) for case, found in zip(cases, outputs, strict=True)]


def extraction_f1(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]], threshold: float
) -> ScoreResult:
    """Micro F1 of span detection over all cases: was each entity found with its exact span.

    `type_agreement` in the details says how often the NLP label was already right.
    """
    hits: Counter[str] = Counter()
    agreed: Counter[str] = Counter()
    extra: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    for match in matched(cases, outputs):
        hits.update(target.type for target, _ in match.hits)
        agreed.update(t.type for t, entity in match.hits if match.type_agrees(t, entity))
        extra.update(entity.nlp_entity_type for entity in match.extra)
        missed.update(item.type for item in match.missed)
    per_type = {}
    for kind in sorted(set(hits) | set(missed)):
        per_type[kind] = {
            "recall": ratio(hits[kind], hits[kind] + missed[kind]),
            "type_agreement": ratio(agreed[kind], hits[kind]),
            "expected": hits[kind] + missed[kind],
        }
    totals = (sum(hits.values()), sum(extra.values()), sum(missed.values()))
    precision, recall, f1 = f1_of(*totals)
    details: dict[str, object] = {
        "precision": precision,
        "recall": recall,
        "true_positives": totals[0],
        "false_positives": totals[1],
        "false_negatives": totals[2],
        "type_agreement": ratio(sum(agreed.values()), totals[0], empty=1.0),
        "unexpected_by_type": dict(sorted(extra.items())),
        "per_type": per_type,
    }
    return ScoreResult(
        name="extraction_f1", value=f1, threshold=threshold, passed=f1 >= threshold, details=details
    )


def high_band_precision(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]], threshold: float
) -> ScoreResult:
    """How often a `high` token has the right span and the right label.

    These skip the LLM, so nothing corrects them later.
    """
    correct = wrong = 0
    for match in matched(cases, outputs):
        for target, entity in match.hits:
            if entity.nlp_confidence is NlpConfidence.HIGH:
                right = match.type_agrees(target, entity)
                correct += right
                wrong += not right
        wrong += sum(e.nlp_confidence is NlpConfidence.HIGH for e in match.extra)
    value = ratio(correct, correct + wrong, empty=1.0)
    return ScoreResult(
        name="high_band_precision",
        value=value,
        threshold=threshold,
        passed=value >= threshold,
        details={"high_tokens": correct + wrong, "correct": correct},
    )


def classification_accuracy(
    outcomes: Sequence[ClassificationOutcome], threshold: float
) -> ScoreResult:
    """Share of golden tokens given the expected category, with a confusion matrix."""
    confusion: dict[str, Counter[str]] = {}
    for item in outcomes:
        confusion.setdefault(item.expected.value, Counter())[item.predicted.value] += 1
    predicted_totals: Counter[str] = Counter()
    for row in confusion.values():
        predicted_totals.update(row)
    per_category = {
        category: {
            "precision": ratio(row[category], predicted_totals[category]),
            "recall": ratio(row[category], sum(row.values())),
        }
        for category, row in confusion.items()
    }
    value = ratio(sum(item.correct for item in outcomes), len(outcomes))
    details: dict[str, object] = {
        "cases": len(outcomes),
        "per_category": per_category,
        "confusion": {expected: dict(row) for expected, row in confusion.items()},
    }
    return ScoreResult(
        name="classification_accuracy",
        value=value,
        threshold=threshold,
        passed=bool(outcomes) and value >= threshold,
        details=details,
    )


def operations(
    outcomes: Sequence[ClassificationOutcome], calls: int, failed_calls: int, usage: LlmUsage
) -> ScoreResult:
    """Cost and behaviour of the ladder. Reported, never gated."""
    tiers = Counter(str(item.tier) for item in outcomes)
    details: dict[str, object] = {
        "resolved_at_tier": {
            tier: ratio(count, len(outcomes)) for tier, count in sorted(tiers.items())
        },
        "llm_calls": calls,
        "valid_output_rate": ratio(calls - failed_calls, calls, empty=1.0),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "mean_latency_ms": round(ratio(usage.latency_ms, calls)),
    }
    value = ratio(calls - failed_calls, calls, empty=1.0)
    return ScoreResult(name="operations", value=value, threshold=None, passed=True, details=details)
