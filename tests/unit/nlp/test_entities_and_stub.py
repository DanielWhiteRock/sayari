"""Spans of one document part become entities with whole-document positions."""

import pytest

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.entities import to_entities, trimmed
from docpipe.infrastructure.nlp.stub_extractor import StubExtractor
from tests.support.nlp import part
from tests.support.nlp_extra import HIGH, LOW, REVIEW, banded

TEXT = "Maria Lopez signed. Then Peter Novak paid 40 kg.\fLaura Bianchi left! Why? Done."


def test_an_entity_carries_the_text_label_and_band_of_its_span() -> None:
    spans = [banded(TEXT, "Maria Lopez", "PERSON", HIGH), banded(TEXT, "40 kg", "QUANTITY", REVIEW)]
    first, second = to_entities(part(TEXT), spans)
    assert (first.text, first.nlp_entity_type, first.nlp_confidence) == (
        "Maria Lopez",
        "PERSON",
        HIGH,
    )
    assert (second.text, second.nlp_entity_type, second.nlp_confidence) == (
        "40 kg",
        "QUANTITY",
        REVIEW,
    )


@pytest.mark.parametrize("base", [0, 1, 250_000])
def test_positions_are_shifted_by_the_offset_of_the_part(base: int) -> None:
    spans = [banded(TEXT, "Peter Novak", "PERSON"), banded(TEXT, "Laura Bianchi", "PERSON")]
    entities = to_entities(part(TEXT, base=base), spans)
    for entity in entities:
        local = TEXT[entity.char_start - base : entity.char_end - base]
        assert local == entity.text
    assert entities[0].char_start == base + TEXT.index("Peter")


@pytest.mark.parametrize(
    ("piece", "page", "sentence"),
    [
        ("Maria Lopez", 4, 20),
        ("Peter Novak", 4, 21),
        ("40 kg", 4, 21),
        ("Laura Bianchi", 5, 22),
        ("Why", 5, 23),
        ("Done", 5, 24),
    ],
)
def test_page_and_sentence_count_on_from_the_parts_first(
    piece: str, page: int, sentence: int
) -> None:
    (entity,) = to_entities(part(TEXT, page=4, sentence=20), [banded(TEXT, piece, "MISC")])
    assert (entity.page_number, entity.sentence_number) == (page, sentence)


def test_a_span_is_numbered_by_where_it_starts_even_if_it_crosses_a_sentence_end() -> None:
    text = "It was Smith. Jones did it."
    (entity,) = to_entities(part(text), [banded(text, "Smith. Jones", "PERSON")])
    assert entity.sentence_number == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Acme Corp", "Acme Corp"),
        ("Acme Corp \n", "Acme Corp"),
        ("\tAcme\N{NO-BREAK SPACE}", "Acme"),
    ],
)
def test_whitespace_around_a_span_is_not_part_of_the_entity(raw: str, expected: str) -> None:
    text = f"x{raw}y"
    (entity,) = to_entities(part(text, base=10), [banded(text, raw, "ORG")])
    assert entity.text == expected
    assert text[entity.char_start - 10 : entity.char_end - 10] == expected


def test_a_span_of_nothing_but_whitespace_is_dropped_and_the_rest_kept() -> None:
    text = "Acme \n\f  Corp"
    spans = [
        banded(text, "Acme", "ORG"),
        banded(text, " \n\f  ", "ORG"),
        banded(text, "Corp", "ORG"),
    ]
    assert [entity.text for entity in to_entities(part(text), spans)] == ["Acme", "Corp"]


def test_entities_come_back_in_the_order_of_the_spans_given() -> None:
    spans = [banded(TEXT, "Laura Bianchi", "PERSON"), banded(TEXT, "Maria Lopez", "PERSON")]
    assert [e.text for e in to_entities(part(TEXT), spans)] == ["Laura Bianchi", "Maria Lopez"]


def test_no_spans_give_no_entities() -> None:
    assert to_entities(part(TEXT), []) == []
    assert to_entities(part(""), []) == []


def test_trimmed_returns_the_range_without_outer_whitespace_only() -> None:
    text = "a  New  York \n b"
    assert trimmed(text, RawSpan(start=1, end=14, label="GPE")) == (3, 12)
    assert text[3:12] == "New  York", "whitespace inside the entity is kept"
    start, end = trimmed(text, RawSpan(start=1, end=3, label="GPE"))
    assert end <= start, "nothing is left of a blank span"


def test_non_ascii_text_keeps_character_offsets_not_byte_offsets() -> None:
    text = "🎉 Zoë Müller paid €36,000 in São Paulo."
    spans = [banded(text, "Zoë Müller", "PERSON"), banded(text, "São Paulo", "GPE")]
    entities = to_entities(part(text, base=100), spans)
    assert [(e.char_start, e.char_end) for e in entities] == [(102, 112), (129, 138)]


def stub(text: str) -> list[tuple[str, str]]:
    return [(e.text, e.nlp_entity_type) for e in StubExtractor().extract(part(text))]


def test_the_stub_finds_runs_of_capitalised_words_and_numbers() -> None:
    assert stub("Then John Smith paid 40 to Acme, said mary.") == [
        ("Then John Smith", "PERSON"),
        ("40", "CARDINAL"),
        ("Acme", "PERSON"),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Total 1,250.00 due.", ["Total", "1,250.00"]),
        ("call 555, then 7.", ["555", "7"]),
        ("Build 3.14.15 shipped.", ["Build", "3.14.15"]),
        ("John\nSmith", ["John", "Smith"]),
        ("John  Smith", ["John", "Smith"]),
        ("iPhone 15", ["Phone", "15"]),
        ("no capitals or digits", []),
        ("", []),
    ],
)
def test_the_stub_keeps_a_number_whole_and_a_name_on_one_line(
    text: str, expected: list[str]
) -> None:
    assert [value for value, _ in stub(text)] == expected


def test_every_stub_entity_is_low_so_stub_runs_exercise_the_llm_stage() -> None:
    entities = StubExtractor().extract(part("Acme Corp paid 500 dollars to John Smith in 2025."))
    assert len(entities) == 4
    assert {entity.nlp_confidence for entity in entities} == {NlpConfidence.LOW}


def test_the_stub_reports_positions_like_the_real_extractor() -> None:
    entities = StubExtractor().extract(part("One.\fTwo 2.", base=50, page=3, sentence=7))
    assert [(e.text, e.char_start, e.page_number, e.sentence_number) for e in entities] == [
        ("One", 50, 3, 7),
        ("Two", 55, 4, 8),
        ("2", 59, 4, 8),
    ]
    assert LOW is entities[0].nlp_confidence
