"""Position rules every Extractor must keep: a part can sit anywhere in a document.

The splitter hands an extractor one part at a time, with the offset, page and sentence
where it starts. Whatever is found must not depend on those three numbers, and the
numbers on the tokens must follow from them.
"""

import pytest

from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.ports import Extractor
from docpipe.infrastructure.nlp.stub_extractor import StubExtractor
from tests.support.nlp import part, seeded_spacy_extractor

LEGAL = (
    "This Agreement is made on 2025-03-01 between Harbor Bank and Kestrel Systems Ltd. "
    "The Tenant shall pay $2,500 per month to the office at 45 Oak Avenue."
)
PAGED = (
    "Maria Lopez paid $40 to Acme Corp.\fPeter Novak signed on 2025-01-31! Did Laura Bianchi "
    "agree?\f\fYes. Zoë Müller countersigned for 12% of the fee."
)
TEXTS = [LEGAL, PAGED]
Found = tuple[str, str, str, int]


@pytest.fixture(params=["spacy", "stub"])
def extractor(request: pytest.FixtureRequest) -> Extractor:
    return seeded_spacy_extractor() if request.param == "spacy" else StubExtractor()


def essence(entities: list[ExtractedEntity], base: int = 0) -> list[Found]:
    """What was found, with positions relative to the start of the part."""
    return [
        (e.text, e.nlp_entity_type, e.nlp_confidence.value, e.char_start - base) for e in entities
    ]


@pytest.mark.parametrize("text", TEXTS, ids=["legal", "paged"])
@pytest.mark.parametrize(("base", "page", "sentence"), [(1, 1, 1), (7_000, 3, 40), (10**7, 900, 9)])
def test_where_a_part_starts_changes_positions_and_nothing_else(
    extractor: Extractor, text: str, base: int, page: int, sentence: int
) -> None:
    at_start = extractor.extract(part(text))
    moved = extractor.extract(part(text, base=base, page=page, sentence=sentence))
    assert essence(moved, base) == essence(at_start)
    assert [e.char_end - e.char_start for e in moved] == [len(e.text) for e in moved]
    assert [e.page_number - page for e in moved] == [e.page_number - 1 for e in at_start]
    assert [e.sentence_number - sentence for e in moved] == [
        e.sentence_number - 1 for e in at_start
    ]


def test_the_page_of_a_token_is_the_first_page_plus_the_form_feeds_before_it(
    extractor: Extractor,
) -> None:
    entities = extractor.extract(part(PAGED, base=300, page=6))
    assert entities
    for entity in entities:
        breaks = PAGED.count("\f", 0, entity.char_start - 300)
        assert entity.page_number == 6 + breaks, entity.text
    assert {entity.page_number for entity in entities} == {6, 7, 9}, "an empty page is counted"


@pytest.mark.parametrize("text", TEXTS, ids=["legal", "paged"])
def test_page_and_sentence_numbers_never_go_down_along_the_text(
    extractor: Extractor, text: str
) -> None:
    entities = extractor.extract(part(text, base=50, page=2, sentence=5))
    pages = [entity.page_number for entity in entities]
    sentences = [entity.sentence_number for entity in entities]
    assert pages == sorted(pages) and sentences == sorted(sentences)


def test_a_sentence_ending_in_any_mark_starts_a_new_sentence_number(extractor: Extractor) -> None:
    entities = extractor.extract(part(PAGED, sentence=10))
    numbers = []
    for piece in ("Peter", "Laura", "12%"):
        position = PAGED.index(piece)
        covering = [e for e in entities if e.char_start <= position < e.char_end]
        numbers.append(covering[0].sentence_number)
    assert numbers == [11, 12, 14], "after '.', after '!', and after both '?' and 'Yes.'"


def test_a_paragraph_repeated_through_a_long_part_yields_the_same_tokens_each_time(
    extractor: Extractor,
) -> None:
    paragraph = LEGAL + "\n\n"
    copies = 20
    once = essence(extractor.extract(part(paragraph)))
    entities = extractor.extract(part(paragraph * copies, base=1_000))
    assert len(entities) == copies * len(once)
    for copy in range(copies):
        start = 1_000 + copy * len(paragraph)
        own = [e for e in entities if start <= e.char_start < start + len(paragraph)]
        assert essence(own, start) == once, f"copy {copy}"


def test_extracting_other_parts_in_between_does_not_change_a_result(extractor: Extractor) -> None:
    first = extractor.extract(part(LEGAL, base=10))
    extractor.extract(part(PAGED, base=99, page=4))
    extractor.extract(part(""))
    assert extractor.extract(part(LEGAL, base=10)) == first


@pytest.mark.parametrize("text", ["", " ", "\n\n\t", "\f", "...", "--- -", "🎉🎉", "()[]{}"])
def test_a_part_without_words_or_numbers_yields_no_tokens(extractor: Extractor, text: str) -> None:
    assert extractor.extract(part(text, base=5, page=2, sentence=3)) == []
