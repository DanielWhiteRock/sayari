"""The real spaCy pipeline with the seeded ruleset."""

import pytest

from docpipe.domain.config_models import RulerPattern, Ruleset
from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES
from tests.support.nlp import part, seed_ruleset, seeded_spacy_extractor


@pytest.fixture(scope="module")
def extractor() -> SpacyExtractor:
    return seeded_spacy_extractor()


def by_text(entities: list[ExtractedEntity]) -> dict[str, ExtractedEntity]:
    return {entity.text: entity for entity in entities}


def test_assignment_example_yields_person_company_and_address(extractor: SpacyExtractor) -> None:
    found = by_text(
        extractor.extract(part("John Smith works at Acme Corp, located at 123 Main St."))
    )
    assert found["John Smith"].nlp_entity_type == "PERSON"
    assert found["John Smith"].nlp_confidence is NlpConfidence.LOW
    assert found["Acme Corp"].nlp_entity_type == "ORG"
    assert found["Acme Corp"].nlp_confidence is NlpConfidence.HIGH
    assert found["123 Main St"].nlp_entity_type == "ADDRESS"
    assert found["123 Main St"].nlp_confidence is NlpConfidence.REVIEW  # fmt: skip


def test_every_number_becomes_a_token(extractor: SpacyExtractor) -> None:
    text = "Invoice 48213 lists 7 items, ref 0091, total $1,250.00, up 12% from twenty units."
    entities = extractor.extract(part(text))
    for number in ["48213", "7", "0091", "1,250.00", "12", "twenty"]:
        position = text.index(number)
        assert any(e.char_start <= position < e.char_end for e in entities), number


def test_bare_number_is_low_band_but_money_and_percent_are_high(extractor: SpacyExtractor) -> None:
    text = "Ticket 48213 cost $1,250.00, which is 12% more."
    found = by_text(extractor.extract(part(text)))
    assert found["48213"].nlp_confidence is NlpConfidence.LOW
    assert found["$1,250.00"].nlp_entity_type == "MONEY"
    assert found["$1,250.00"].nlp_confidence is NlpConfidence.HIGH
    assert found["12%"].nlp_entity_type == "PERCENT"
    assert found["12%"].nlp_confidence is NlpConfidence.HIGH


def test_number_inside_an_address_is_not_a_separate_token(extractor: SpacyExtractor) -> None:
    entities = extractor.extract(part("The office is at 900 Market Street today."))
    assert "900" not in by_text(entities)
    assert by_text(entities)["900 Market Street"].nlp_entity_type == "ADDRESS"


def test_iso_date_is_a_high_band_date_not_a_bare_number(extractor: SpacyExtractor) -> None:
    found = by_text(extractor.extract(part("The lease expires on 2026-06-30 at the latest.")))
    assert found["2026-06-30"].nlp_entity_type == "DATE"
    assert found["2026-06-30"].nlp_confidence is NlpConfidence.HIGH


def test_types_outside_extracted_types_are_dropped() -> None:
    text = "Maria Lopez flew to Berlin and Madrid."
    everything = by_text(
        SpacyExtractor(Ruleset(version=1, patterns=[]), SPACY_DEFAULT_TYPES).extract(part(text))
    )
    only_people = SpacyExtractor(Ruleset(version=1, patterns=[]), frozenset({"PERSON"})).extract(
        part(text)
    )
    assert "Berlin" in everything
    assert {entity.nlp_entity_type for entity in only_people} == {"PERSON"}  # fmt: skip


def test_ruler_labels_survive_the_extracted_types_filter() -> None:
    extractor = SpacyExtractor(seed_ruleset(), frozenset({"PERSON"}))
    found = by_text(extractor.extract(part("Send it to 45 Oak Avenue please.")))
    assert found["45 Oak Avenue"].nlp_entity_type == "ADDRESS"


def test_page_and_sentence_numbers_continue_from_the_part(extractor: SpacyExtractor) -> None:
    text = "Maria Lopez signed. Then Peter Novak signed.\fLaura Bianchi signed last."
    found = by_text(extractor.extract(part(text, base=1000, page=4, sentence=20)))
    assert (found["Maria Lopez"].page_number, found["Maria Lopez"].sentence_number) == (4, 20)
    assert (found["Peter Novak"].page_number, found["Peter Novak"].sentence_number) == (4, 21)
    assert (found["Laura Bianchi"].page_number, found["Laura Bianchi"].sentence_number) == (5, 22)
    assert found["Maria Lopez"].char_start == 1000


def test_phrase_pattern_from_a_researcher_is_matched() -> None:
    pattern = RulerPattern(label="PRODUCT", pattern="Widget Pro", confidence=NlpConfidence.HIGH)
    extractor = SpacyExtractor(Ruleset(version=2, patterns=[pattern]), SPACY_DEFAULT_TYPES)
    found = by_text(extractor.extract(part("We sell the Widget Pro in stores.")))
    assert found["Widget Pro"].nlp_entity_type == "PRODUCT"


def test_ruler_and_model_disagreement_is_review() -> None:
    pattern = RulerPattern(label="PRODUCT", pattern="Maria Lopez", confidence=NlpConfidence.HIGH)
    extractor = SpacyExtractor(Ruleset(version=2, patterns=[pattern]), SPACY_DEFAULT_TYPES)
    found = by_text(extractor.extract(part("Yesterday Maria Lopez signed the contract in Berlin.")))
    assert found["Maria Lopez"].nlp_entity_type == "PRODUCT"
    assert found["Maria Lopez"].nlp_confidence is NlpConfidence.REVIEW


def test_empty_and_whitespace_parts_yield_nothing(extractor: SpacyExtractor) -> None:
    assert extractor.extract(part(" \n\f ")) == []


def test_golden_extraction_examples_are_all_found(extractor: SpacyExtractor) -> None:
    """Every ruler-backed entity of the first golden cases is found with its exact span."""
    cases = [
        ("Harbor Bank raised its rate by 0.5 percent.", ["Harbor Bank", "0.5 percent"]),
        ("Kestrel Systems shipped 18 units worth €36,000.", ["Kestrel Systems", "18", "€36,000"]),
        ("Send the parcel to 45 Oak Avenue before March 3, 2025.", ["45 Oak Avenue"]),
        ("Payment of 500 dollars was received.", ["500 dollars"]),
    ]
    for text, expected in cases:
        found = by_text(extractor.extract(part(text)))
        assert all(item in found for item in expected), (text, sorted(found))


def test_rule_match_does_not_swallow_the_sentence_period(extractor: SpacyExtractor) -> None:
    found = by_text(extractor.extract(part("We met at 12 Mill Road. Silverpine Inc. paid.")))
    assert "12 Mill Road" in found and "Silverpine Inc" in found


def test_lone_period_token_is_not_emptied() -> None:
    pattern = RulerPattern(label="PRODUCT", pattern=[{"ORTH": "."}], confidence=NlpConfidence.LOW)
    extractor = SpacyExtractor(Ruleset(version=2, patterns=[pattern]), frozenset())
    assert [entity.text for entity in extractor.extract(part("Stop ."))] == ["."]
