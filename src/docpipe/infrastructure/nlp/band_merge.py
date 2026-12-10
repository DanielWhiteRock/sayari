"""Merge statistical-model spans and ruler spans into one list with a confidence band."""

from collections.abc import Sequence
from typing import Self

from pydantic import Field, model_validator

from docpipe.domain.base import Frozen
from docpipe.domain.enums import NlpConfidence

CATCH_ALL_LABEL = "CARDINAL"
Banded = tuple["RawSpan", NlpConfidence]


class RawSpan(Frozen):
    """A labelled character range within one document part."""

    start: int = Field(ge=0)
    end: int
    label: str

    @model_validator(mode="after")
    def end_is_after_start(self) -> Self:
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self

    def overlaps(self, other: "RawSpan") -> bool:
        return self.start < other.end and other.start < self.end

    @property
    def length(self) -> int:
        return self.end - self.start


def is_catch_all(item: Banded) -> bool:
    """The every-number rule: it adds numbers nothing else found and never overrides."""
    return item[0].label == CATCH_ALL_LABEL and item[1] is NlpConfidence.LOW


def longest_first(items: Sequence[Banded]) -> list[Banded]:
    """Greedy choice of non-overlapping spans: longest, then earliest, then by label."""
    chosen: list[Banded] = []
    for item in sorted(items, key=lambda it: (-it[0].length, it[0].start, it[0].label)):
        if not any(item[0].overlaps(kept) for kept, _ in chosen):
            chosen.append(item)
    return chosen


def band_against_model(item: Banded, model: Sequence[RawSpan]) -> Banded:
    """A ruler span keeps its band unless an overlapping model span has another label."""
    span, band = item
    disagrees = any(span.overlaps(other) and other.label != span.label for other in model)
    return (span, NlpConfidence.REVIEW if disagrees else band)


def merge_spans(model: Sequence[RawSpan], ruler: Sequence[Banded]) -> list[Banded]:
    """Specific ruler spans win over model spans; the catch-all only fills gaps."""
    specific = longest_first([item for item in ruler if not is_catch_all(item)])
    merged = [band_against_model(item, model) for item in specific]
    merged += [
        (span, NlpConfidence.LOW)
        for span in model
        if not any(span.overlaps(kept) for kept, _ in specific)
    ]
    # Longest first, each checked against what is kept: a long match that loses to a model
    # span must not take the shorter number beside it down with it.
    catch_all = [item for item in ruler if is_catch_all(item)]
    for item in sorted(catch_all, key=lambda it: (-it[0].length, it[0].start)):
        if not any(item[0].overlaps(kept) for kept, _ in merged):
            merged.append(item)
    return sorted(merged, key=lambda it: it[0].start)
