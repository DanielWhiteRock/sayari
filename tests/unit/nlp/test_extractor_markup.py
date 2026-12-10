"""The whole extractor on text with citation marks, markup, qualifiers and hyphen prefixes.

Each case is a general rule of the annotation guidelines that a rule match or a capitalised
word used to break: a span is the bare entity, never a mark, markup or a qualifier.
"""

from functools import cache
from pathlib import Path

from docpipe.domain.config_models import Ruleset
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.seeds.loader import read_seed_files
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES
from tests.support.nlp import part, seeded_spacy_extractor


@cache
def live_extractor() -> SpacyExtractor:
    """The ruleset the stack runs with, for rules the test fixture does not carry."""
    files = read_seed_files(Path(__file__).resolve().parents[3] / "seeds")
    ruleset = Ruleset(version=files.ruleset_version, patterns=files.patterns)
    return SpacyExtractor(ruleset, SPACY_DEFAULT_TYPES)


def texts(text: str) -> list[str]:
    return [item.text for item in seeded_spacy_extractor().extract(part(text))]


def test_a_citation_mark_is_never_part_of_a_token() -> None:
    found = texts("He was born in Boston, New England.[10] Later he moved to Leeds.[4]")
    assert not any("[" in item or "]" in item for item in found), found
    assert "England.[10" not in found


def test_a_name_followed_by_a_citation_mark_is_still_found_whole() -> None:
    found = texts("Mention is made of it by Cotton Mather,[11] in his church history.")
    assert "Cotton Mather" in found


def test_a_rule_match_drops_the_article_that_opens_a_sentence() -> None:
    text = "Monday, March 2, 2026\n\nThe Green Party of England won the seat."
    found = [item.text for item in live_extractor().extract(part(text))]
    assert "The Green Party of England" not in found
    assert "Green Party of England" in found


def test_only_and_just_are_qualifiers_not_part_of_the_number() -> None:
    found = texts("He wrote many pieces, but only one of them was printed. Just 40 copies sold.")
    assert "only one" not in found and "one" in found
    assert "Just 40" not in found and "40" in found


def test_a_name_after_a_lower_case_hyphen_prefix_is_a_candidate() -> None:
    found = texts("Gateways can translate non-HTTP information systems for the clients.")
    assert "HTTP" in found


def test_a_hyphenated_name_stays_one_word() -> None:
    found = texts("They drank Coca-Cola at the party in the evening.")
    assert "Cola" not in found


def test_a_number_in_markup_is_the_number_alone() -> None:
    found = texts("This document and :pep:`257` were adapted from the essay.")
    assert "257" in found
    assert not any("pep" in item for item in found), found


def test_a_role_word_after_a_party_is_not_part_of_its_name() -> None:
    text = "She will become the fifth Green Party MP, the party said on Friday."
    found = [item.text for item in live_extractor().extract(part(text))]
    assert "Green Party MP" not in found
    assert "Green Party" in found


def test_a_place_and_a_person_after_a_role_of_are_two_tokens() -> None:
    text = "The Mayor of Greater Lancashire Tom Hartley had applied to stand as the candidate."
    found = [item.text for item in live_extractor().extract(part(text))]
    assert "Greater Lancashire Tom Hartley" not in found, found
    assert "Tom Hartley" in found and "Greater Lancashire" in found, found


def test_an_institution_after_a_role_of_stays_whole() -> None:
    text = "The board advises the Director of the Rural Housing Finance Development Fund on loans."
    found = [item.text for item in live_extractor().extract(part(text))]
    assert "Development Fund" not in found, found
    assert "Rural Housing Finance Development Fund" in found, found


def test_a_one_letter_language_before_code_is_a_candidate() -> None:
    found = texts("The R code and the C implementation share one parser. A grade C student.")
    assert found.count("R") == 1 and found.count("C") == 1, found


def test_a_plural_label_word_is_not_joined_to_its_number() -> None:
    text = "Amendments cover Hollow Creek Nuclear Plant, Units 1 and 2. See Sections 4 and 5."
    found = [item.text for item in live_extractor().extract(part(text))]
    assert "Units 1" not in found and "Sections 4" not in found, found
    assert {"1", "2", "4", "5"} <= set(found), found
