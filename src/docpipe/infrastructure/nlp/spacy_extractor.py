"""spaCy extraction: the statistical model and a rule pipeline, run separately and merged."""

from functools import cache

import spacy
from spacy.language import Language

from docpipe.domain.config_models import Ruleset
from docpipe.domain.entities import DocumentPart, ExtractedEntity
from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import RawSpan, merge_spans
from docpipe.infrastructure.nlp.entities import to_entities
from docpipe.infrastructure.nlp.measurements import split_ranges, with_units
from docpipe.infrastructure.nlp.name_joining import join_names
from docpipe.infrastructure.nlp.name_propagation import propagate_names
from docpipe.infrastructure.nlp.proper_nouns import CANDIDATE_LABEL, add_proper_nouns
from docpipe.infrastructure.nlp.span_cleanup import clean_spans
from docpipe.infrastructure.nlp.span_splitting import split_office_holder

MODEL_NAME = "en_core_web_sm"
UNUSED_PIPES = ["parser", "lemmatizer", "tagger", "attribute_ruler"]
SPANS_KEY = "ruler"


@cache
def load_model() -> Language:
    """The statistical model, loaded once per process."""
    return spacy.load(MODEL_NAME, exclude=UNUSED_PIPES)


def build_ruler(ruleset: Ruleset) -> Language:
    """A tokenizer-only pipeline whose ruler keeps every match, overlaps included."""
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe(
        "span_ruler",
        config={"spans_key": SPANS_KEY, "annotate_ents": False, "validate": True},
    )
    ruler.add_patterns(  # type: ignore[attr-defined]
        [
            {"label": item.label, "pattern": item.pattern, "id": str(position)}
            for position, item in enumerate(ruleset.patterns)
        ]
    )
    return nlp


def end_without_period(text: str, start: int, end: int) -> int:
    """A rule match ending in an abbreviation token ("St.", "Inc.") stops before the period."""
    return end - 1 if end - start > 1 and text[end - 1] == "." else end


class SpacyExtractor:
    def __init__(self, ruleset: Ruleset, extracted_types: frozenset[str]) -> None:
        self._bands = [item.confidence for item in ruleset.patterns]
        self._ruler = build_ruler(ruleset) if ruleset.patterns else None
        self._extracted_types = extracted_types

    def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
        merged = merge_spans(self._model_spans(part.text), self._ruler_spans(part.text))
        merged = split_ranges(part.text, with_units(part.text, merged))
        if CANDIDATE_LABEL in self._extracted_types:
            merged = add_proper_nouns(part.text, merged)
        # After the capitalised runs: a run can grow a person over the place before it.
        merged = [
            (piece, band) for span, band in merged for piece in split_office_holder(part.text, span)
        ]
        return to_entities(part, propagate_names(part.text, join_names(part.text, merged)))

    def _model_spans(self, text: str) -> list[RawSpan]:
        """Entities from the statistical model, limited to the configured types."""
        doc = load_model()(text)
        spans = [
            RawSpan(start=ent.start_char, end=ent.end_char, label=ent.label_)
            for ent in doc.ents
            if ent.label_ in self._extracted_types and ent.end_char > ent.start_char
        ]
        return clean_spans(text, spans)

    def _ruler_spans(self, text: str) -> list[tuple[RawSpan, NlpConfidence]]:
        """Every rule match, cleaned like a model span, with the band of its pattern.

        A token can carry a citation mark ("England.[10") or a sentence-opening article,
        so a match is trimmed the same way; each piece keeps the pattern's band.
        """
        if self._ruler is None:
            return []
        doc = self._ruler(text)  # keep the Doc alive while its span group is read
        return [
            (piece, self._bands[int(span.id_)])
            for span in doc.spans[SPANS_KEY]
            if (end := end_without_period(text, span.start_char, span.end_char)) > span.start_char
            for piece in clean_spans(
                text, [RawSpan(start=span.start_char, end=end, label=span.label_)]
            )
        ]
