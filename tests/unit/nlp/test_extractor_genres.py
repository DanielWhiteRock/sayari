"""The whole extractor on short texts of different kinds, checked against the business rules.

The statistical model's labels are its own business and are not asserted here. What is
asserted is what the pipeline promises around the model: every number is a token, a rule
a person wrote decides the band, and a token is the bare entity of the annotation
guidelines (no article, no title, no approximator; a range is two entities).
"""

import itertools
import re

import pytest

from docpipe.domain.config_models import Ruleset
from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor, end_without_period
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES
from tests.support.nlp import part, seed_ruleset, seeded_spacy_extractor

HIGH, LOW, REVIEW = NlpConfidence.HIGH, NlpConfidence.LOW, NlpConfidence.REVIEW
GENRES = {
    "legal": (
        "This Agreement is made on 2025-03-01 between Harbor Bank and Kestrel Systems Ltd. "
        "The Tenant shall pay $2,500 per month, plus 5% interest on late sums, to the office "
        "at 45 Oak Avenue. Under Clause 12 the term runs from 2025 to 2028, and Mr. Alan Reyes "
        "signs for the Landlord."
    ),
    "technical": (
        "Step 3 installs version 2 of the driver on 16 nodes. Each node needs 32 GB of memory "
        "and a 500 m cable; see Table 4 and Figure 2 on page 12. The job ran for 90 minutes at "
        "75% load and used port 8080."
    ),
    "news": (
        "Prime Minister Keir Starmer said on Tuesday that more than 30,000 homes lost power "
        "after the storm hit Manchester. Officials at Northgrid Group put the damage at "
        "£12 million. Starmer will visit the city next week, the BBC reported today."
    ),
    "fiction": (
        "Elizabeth Bennet walked the three miles to Netherfield, where Mr. Darcy had waited "
        'since noon. "You are late," said Darcy. Elizabeth laughed; she had left Longbourn at '
        "9:00 and counted 12 carriages on the road."
    ),
    "invoice": (
        "Invoice 48213 lists 7 items for Room 12. Ticket 0091 was closed on 12 June 2023. "
        "The buyer received 18 units worth €36,000."
    ),
    "science": (
        "The Tagus (Tejo) is 1,007 km long and drains a wide basin. Temperatures range from "
        "10 to 15 °C, and rainfall fell 22-23% from 1990 to 1995."
    ),
}
NOT_PART_OF_AN_ENTITY = re.compile(
    r"^(?:the|a|an|mr|mrs|dr|prime minister|president|more than|about|over|nearly)\b",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def found() -> dict[str, list[ExtractedEntity]]:
    extractor = seeded_spacy_extractor()
    return {genre: extractor.extract(part(text)) for genre, text in GENRES.items()}


def at(entities: list[ExtractedEntity], text: str, piece: str) -> ExtractedEntity:
    """The entity that starts exactly where `piece` first occurs."""
    start = text.index(piece)
    matches = [entity for entity in entities if entity.char_start == start]
    assert matches, f"no entity starts at {piece!r}: {[e.text for e in entities]}"
    return matches[0]


@pytest.mark.parametrize("genre", GENRES)
def test_every_number_in_the_text_is_inside_exactly_one_token(
    genre: str, found: dict[str, list[ExtractedEntity]]
) -> None:
    for number in re.finditer(r"\d+", GENRES[genre]):
        holders = [e for e in found[genre] if e.char_start <= number.start() < e.char_end]
        assert len(holders) == 1, (number.group(), [e.text for e in found[genre]])


@pytest.mark.parametrize("genre", GENRES)
def test_no_token_carries_an_article_a_title_an_approximator_or_a_possessive(
    genre: str, found: dict[str, list[ExtractedEntity]]
) -> None:
    for entity in found[genre]:
        assert not NOT_PART_OF_AN_ENTITY.match(entity.text), entity.text
        assert not entity.text.endswith(("'s", "’s", ",", ";", '"')), entity.text  # noqa: RUF001


@pytest.mark.parametrize(
    ("genre", "text", "kind", "band"),
    [
        ("legal", "2025-03-01", "DATE", HIGH),
        ("legal", "Harbor Bank", "ORG", HIGH),
        ("legal", "Kestrel Systems Ltd", "ORG", HIGH),
        ("legal", "$2,500", "MONEY", HIGH),
        ("legal", "5%", "PERCENT", HIGH),
        ("legal", "45 Oak Avenue", "ADDRESS", REVIEW),
        ("technical", "75%", "PERCENT", HIGH),
        ("news", "Northgrid Group", "ORG", HIGH),
        ("news", "£12 million", "MONEY", HIGH),
        ("invoice", "12 June 2023", "DATE", HIGH),
        ("invoice", "€36,000", "MONEY", HIGH),
        ("science", "23%", "PERCENT", HIGH),
    ],
)
def test_what_a_rule_matches_gets_the_rules_label_and_band_in_any_kind_of_text(
    genre: str, text: str, kind: str, band: NlpConfidence, found: dict[str, list[ExtractedEntity]]
) -> None:
    entity = at(found[genre], GENRES[genre], text)
    assert (entity.text, entity.nlp_entity_type, entity.nlp_confidence) == (text, kind, band)


@pytest.mark.parametrize(
    ("genre", "labelled", "number"),
    [
        ("technical", "Step 3", "3"),
        ("technical", "version 2", "2"),
        ("technical", "Table 4", "4"),
        ("technical", "Figure 2", "2"),
        ("technical", "page 12", "12"),
        ("technical", "port 8080", "8080"),
        ("invoice", "Invoice 48213", "48213"),
        ("invoice", "Room 12", "12"),
        ("invoice", "Ticket 0091", "0091"),
        ("legal", "Clause 12", "12"),
    ],
)
def test_a_label_word_keeps_its_number_a_number(
    genre: str, labelled: str, number: str, found: dict[str, list[ExtractedEntity]]
) -> None:
    """ "Invoice 48213" is not a name: the token is the number, a bare `low` CARDINAL."""
    text = GENRES[genre]
    start = text.index(labelled) + len(labelled) - len(number)
    entity = next(e for e in found[genre] if e.char_start == start)
    assert (entity.text, entity.nlp_entity_type, entity.nlp_confidence) == (number, "CARDINAL", LOW)


@pytest.mark.parametrize("name", ["Apollo 11", "Falcon 9", "Windows 11"])
def test_a_name_that_carries_a_number_is_one_token(name: str) -> None:
    text = f"The engineers said that {name} worked on the first attempt."
    entities = seeded_spacy_extractor().extract(part(text))
    assert name in [entity.text for entity in entities]


def test_news_a_title_and_an_approximator_are_left_out_and_a_surname_is_found_again(
    found: dict[str, list[ExtractedEntity]],
) -> None:
    text, entities = GENRES["news"], found["news"]
    assert at(entities, text, "Keir Starmer").text == "Keir Starmer"
    assert at(entities, text, "30,000").text == "30,000"
    later = at(entities, text, "Starmer will")
    assert (later.text, later.nlp_entity_type, later.nlp_confidence) == ("Starmer", "PERSON", LOW)
    texts = [entity.text for entity in entities]
    assert "today" not in texts, "a vague time word names no date"
    assert "next week" in texts, "a relative date does"


def test_fiction_a_courtesy_title_is_dropped_and_first_names_are_found_again(
    found: dict[str, list[ExtractedEntity]],
) -> None:
    text, entities = GENRES["fiction"], found["fiction"]
    people = [entity.text for entity in entities if entity.nlp_entity_type == "PERSON"]
    assert people == ["Elizabeth Bennet", "Darcy", "Darcy", "Elizabeth"]
    assert at(entities, text, "Darcy had").char_start == text.index("Mr. Darcy") + 4


def test_science_units_parentheses_and_ranges_follow_the_span_rules(
    found: dict[str, list[ExtractedEntity]],
) -> None:
    text, entities = GENRES["science"], found["science"]
    texts = [entity.text for entity in entities]
    assert at(entities, text, "1,007").text == "1,007 km"
    assert at(entities, text, "1,007").nlp_entity_type == "QUANTITY"
    assert "Tagus" in texts and "Tejo" in texts, "a name and its other name in parentheses"
    assert [at(entities, text, piece).text for piece in ("10 to", "15 °C")] == ["10", "15 °C"]
    assert [at(entities, text, piece).text for piece in ("22-", "23%")] == ["22", "23%"]
    assert [at(entities, text, piece).text for piece in ("1990", "1995")] == ["1990", "1995"]


def test_legal_both_years_of_a_term_are_tokens_of_their_own(
    found: dict[str, list[ExtractedEntity]],
) -> None:
    text, entities = GENRES["legal"], found["legal"]
    assert [at(entities, text, year).text for year in ("2025 to", "2028")] == ["2025", "2028"]
    assert at(entities, text, "Alan Reyes").text == "Alan Reyes"


def test_a_range_written_with_between_is_two_entities() -> None:
    text = "Rainfall fell between 1990 and 1995 across the basin."
    texts = [entity.text for entity in seeded_spacy_extractor().extract(part(text))]
    assert texts == ["1990", "1995"]


def test_a_headline_with_a_company_in_it_yields_no_overlapping_tokens() -> None:
    text = "Acme Corp Buys Rival Firm\n\nBy Tom Brown\n\nThe deal closed on 2025-01-31."
    entities = seeded_spacy_extractor().extract(part(text))
    spans = sorted((entity.char_start, entity.char_end) for entity in entities)
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans)), spans


def test_candidates_for_unknown_capitalised_words_are_offered_only_when_asked_for() -> None:
    text = "The Tenant shall pay Harbor Bank through Zentrix before Friday."
    with_candidates = seeded_spacy_extractor().extract(part(text))
    without = SpacyExtractor(seed_ruleset(), SPACY_DEFAULT_TYPES - {"MISC"}).extract(part(text))
    assert [e.text for e in with_candidates if e.nlp_entity_type == "MISC"] == ["Tenant"]
    assert without == [e for e in with_candidates if e.nlp_entity_type != "MISC"]


def test_without_rules_nothing_is_certain_and_nothing_is_an_address() -> None:
    text = "Harbor Bank paid $2,500 on 2025-03-01 at 45 Oak Avenue for item 7 and code 8080."
    bare = SpacyExtractor(Ruleset(version=1, patterns=[]), SPACY_DEFAULT_TYPES).extract(part(text))
    assert bare and {entity.nlp_confidence for entity in bare} == {LOW}
    assert "ADDRESS" not in {entity.nlp_entity_type for entity in bare}
    seeded = seeded_spacy_extractor().extract(part(text))
    assert {e.nlp_confidence for e in seeded} == {HIGH, REVIEW, LOW}


def test_web_and_mail_addresses_yield_no_tokens_for_the_names_inside_them() -> None:
    text = "Contact Jane Doe at jane.doe@example.com or https://example.com/team/Jane_Doe today."
    entities = seeded_spacy_extractor().extract(part(text))
    assert [entity.text for entity in entities] == ["Jane Doe"]


@pytest.mark.parametrize(
    ("text", "start", "end", "expected"),
    [
        ("at 12 Mill Rd. Then", 3, 14, 13),  # "12 Mill Rd." ends before the period
        ("at 12 Mill Road then", 3, 15, 15),
        ("Stop .", 5, 6, 6),  # a match that is only a period is not emptied
        ("U.S.", 0, 4, 3),
    ],
)
def test_a_rule_match_stops_before_a_final_period(
    text: str, start: int, end: int, expected: int
) -> None:
    assert end_without_period(text, start, end) == expected
