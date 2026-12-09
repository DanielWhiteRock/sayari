"""Deterministic scorers: the same inputs always give the same numbers."""

from collections import Counter
from collections.abc import Sequence

from docpipe.application.evaluation.models import ClassificationOutcome, ScoreResult
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import ExtractedEntity, LlmUsage
from docpipe.domain.enums import NlpConfidence
from docpipe.domain.golden import extraction_expectation

Span = tuple[int, int, str]  # start, end, type


def ratio(part: int, whole: int, empty: float = 0.0) -> float:
    return part / whole if whole else empty


def f1_of(true_pos: int, false_pos: int, false_neg: int) -> tuple[float, float, float]:
    """Precision, recall and F1. With nothing expected and nothing found, all three are 1."""
    if true_pos + false_pos + false_neg == 0:
        return 1.0, 1.0, 1.0
    precision = ratio(true_pos, true_pos + false_pos)
    recall = ratio(true_pos, true_pos + false_neg)
    return precision, recall, ratio(2 * true_pos, 2 * true_pos + false_pos + false_neg)


def expected_spans(case: GoldenCase) -> set[Span]:
    entities = extraction_expectation(case).entities
    return {(item.char_start, item.char_end, item.type) for item in entities}


def found_spans(entities: Sequence[ExtractedEntity]) -> set[Span]:
    return {(item.char_start, item.char_end, item.nlp_entity_type) for item in entities}


def paired(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]]
) -> list[tuple[set[Span], Sequence[ExtractedEntity]]]:
    if len(cases) != len(outputs):
        raise ValueError("extraction scoring needs one output per case")
    return [(expected_spans(case), found) for case, found in zip(cases, outputs, strict=True)]


def extraction_f1(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]], threshold: float
) -> ScoreResult:
    """Micro F1 over all cases. An entity counts only with the exact span and type."""
    hits: Counter[str] = Counter()
    extra: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    for expected, found_entities in paired(cases, outputs):
        found = found_spans(found_entities)
        hits.update(span[2] for span in expected & found)
        extra.update(span[2] for span in found - expected)
        missed.update(span[2] for span in expected - found)
    per_type = {}
    for kind in sorted(set(hits) | set(missed)):
        precision, recall, f1 = f1_of(hits[kind], extra[kind], missed[kind])
        per_type[kind] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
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
        "per_type": per_type,
    }
    return ScoreResult(
        name="extraction_f1", value=f1, threshold=threshold, passed=f1 >= threshold, details=details
    )


def high_band_precision(
    cases: Sequence[GoldenCase], outputs: Sequence[Sequence[ExtractedEntity]], threshold: float
) -> ScoreResult:
    """How often a `high` token is right. These skip the LLM, so nothing corrects them later."""
    high = correct = 0
    for expected, found_entities in paired(cases, outputs):
        confident = [item for item in found_entities if item.nlp_confidence is NlpConfidence.HIGH]
        high += len(confident)
        correct += len(found_spans(confident) & expected)
    value = ratio(correct, high, empty=1.0)
    return ScoreResult(
        name="high_band_precision",
        value=value,
        threshold=threshold,
        passed=value >= threshold,
        details={"high_tokens": high, "correct": correct},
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
