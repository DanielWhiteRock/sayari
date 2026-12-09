"""Turn merged spans of one part into extracted entities with absolute positions."""

from collections.abc import Sequence

from docpipe.domain.entities import DocumentPart, ExtractedEntity
from docpipe.domain.enums import NlpConfidence
from docpipe.domain.positions import PositionIndex
from docpipe.infrastructure.nlp.band_merge import RawSpan


def trimmed(text: str, span: RawSpan) -> tuple[int, int]:
    """The span's range without leading or trailing whitespace."""
    raw = text[span.start : span.end]
    start = span.start + len(raw) - len(raw.lstrip())
    return start, start + len(raw.strip())


def to_entities(
    part: DocumentPart, spans: Sequence[tuple[RawSpan, NlpConfidence]]
) -> list[ExtractedEntity]:
    """Offsets become whole-document positions; page and sentence continue from the part."""
    index = PositionIndex(part.text)
    entities: list[ExtractedEntity] = []
    for span, band in spans:
        start, end = trimmed(part.text, span)
        if end <= start:
            continue
        entities.append(
            ExtractedEntity(
                text=part.text[start:end],
                nlp_entity_type=span.label,
                char_start=part.base_offset + start,
                char_end=part.base_offset + end,
                page_number=part.first_page + index.pages_before(start),
                sentence_number=part.first_sentence + index.sentences_before(start),
                nlp_confidence=band,
            )
        )
    return entities
