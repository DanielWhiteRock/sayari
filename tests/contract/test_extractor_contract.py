"""Rules every Extractor must keep, run against each implementation."""

import itertools

import pytest

from docpipe.domain.entities import DocumentPart
from docpipe.domain.ports import Extractor
from docpipe.infrastructure.nlp.stub_extractor import StubExtractor
from tests.support.nlp import part, seeded_spacy_extractor

PARTS = [
    part("John Smith works at Acme Corp, located at 123 Main St."),
    part("Invoice 48213 totals $1,250.00.\fDue 2025-01-31, up 12%.", base=5000, page=3),
    part("  \n\n Zoë Müller paid €36,000 — in São Paulo — on 12 June 2023. 🎉 Done.", base=17),
    part("no entities here at all", base=3),
    part("7", base=99, page=2, sentence=8),
    part("\f\f\n"),
    part("Ahmed Khan met Sofia Rossi. " * 40, base=100_000, page=12, sentence=900),
]  # fmt: skip


@pytest.fixture(params=["spacy", "stub"])
def extractor(request: pytest.FixtureRequest) -> Extractor:
    return seeded_spacy_extractor() if request.param == "spacy" else StubExtractor()


@pytest.mark.parametrize("piece", PARTS, ids=range(len(PARTS)))
def test_offsets_are_absolute_and_slice_back_to_the_text(
    extractor: Extractor, piece: DocumentPart
) -> None:
    for entity in extractor.extract(piece):
        start = entity.char_start - piece.base_offset
        end = entity.char_end - piece.base_offset
        assert 0 <= start < end <= len(piece.text)
        assert piece.text[start:end] == entity.text


@pytest.mark.parametrize("piece", PARTS, ids=range(len(PARTS)))
def test_pages_and_sentences_never_go_below_the_parts_first(
    extractor: Extractor, piece: DocumentPart
) -> None:
    for entity in extractor.extract(piece):
        assert entity.page_number >= piece.first_page
        assert entity.sentence_number >= piece.first_sentence


@pytest.mark.parametrize("piece", PARTS, ids=range(len(PARTS)))
def test_entities_are_ordered_and_never_overlap(extractor: Extractor, piece: DocumentPart) -> None:
    entities = extractor.extract(piece)
    spans = [(entity.char_start, entity.char_end) for entity in entities]
    assert len(set(spans)) == len(spans) and spans == sorted(spans)
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans))


@pytest.mark.parametrize("piece", PARTS, ids=range(len(PARTS)))
def test_entity_text_is_never_blank_or_padded(extractor: Extractor, piece: DocumentPart) -> None:
    for entity in extractor.extract(piece):
        assert entity.text == entity.text.strip() != ""


def test_extraction_is_repeatable(extractor: Extractor) -> None:
    assert extractor.extract(PARTS[1]) == extractor.extract(PARTS[1])


def test_page_number_rises_after_a_form_feed(extractor: Extractor) -> None:
    entities = extractor.extract(PARTS[1])
    before = [e for e in entities if e.char_start < 5000 + PARTS[1].text.index("\f")]
    after = [e for e in entities if e.char_start > 5000 + PARTS[1].text.index("\f")]
    assert before and after
    assert {e.page_number for e in before} == {3} and {e.page_number for e in after} == {4}


def test_every_digit_run_is_inside_some_entity(extractor: Extractor) -> None:
    piece = PARTS[1]
    entities = extractor.extract(piece)
    for number in ["48213", "1,250.00", "2025", "12"]:
        position = piece.base_offset + piece.text.index(number)
        assert any(e.char_start <= position < e.char_end for e in entities), number
