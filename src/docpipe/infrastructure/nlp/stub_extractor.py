"""A dependency-free extractor for tests: capitalised word runs and numbers."""

import re

from docpipe.domain.entities import DocumentPart, ExtractedEntity
from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.entities import to_entities

WORD = r"[A-Z][^\W\d_]*"
PATTERN = re.compile(rf"(?P<PERSON>{WORD}(?: {WORD})*)|(?P<CARDINAL>\d+(?:[.,]\d+)*)")


class StubExtractor:
    def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
        spans = [
            (RawSpan(start=match.start(), end=match.end(), label=str(match.lastgroup)),
             NlpConfidence.LOW)
            for match in PATTERN.finditer(part.text)
        ]  # fmt: skip
        return to_entities(part, spans)
