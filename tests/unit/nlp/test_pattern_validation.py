"""A ruleset draft is checked by spaCy itself, and against limits, before it is stored."""

import pytest

from docpipe.domain.config_models import RulerPattern
from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.pattern_validation import (
    MAX_PATTERNS,
    MAX_REGEX_CHARS,
    InvalidPattern,
    regex_strings,
    validate_patterns,
)
from tests.support.nlp import seed_ruleset

TokenPattern = list[dict[str, object]]


def rule(pattern: TokenPattern | str, label: str = "PRODUCT") -> RulerPattern:
    return RulerPattern(label=label, pattern=pattern, confidence=NlpConfidence.LOW)


def test_the_seeded_ruleset_is_valid() -> None:
    validate_patterns(seed_ruleset().patterns)


def test_no_patterns_at_all_is_a_valid_ruleset() -> None:
    validate_patterns([])


@pytest.mark.parametrize(
    "pattern",
    [
        "Widget Pro",
        [{"LOWER": "widget"}, {"IS_DIGIT": True, "OP": "?"}],
        [{"TEXT": {"REGEX": r"^[A-Z]{2}-\d{4}$"}}],
        [{"LOWER": {"IN": ["inc", "ltd"]}}, {"LENGTH": {">=": 2}}],
        [{"SHAPE": "dddd"}, {"ORTH": "-"}, {"SHAPE": "dd"}],
    ],
)
def test_a_well_formed_pattern_is_accepted(pattern: TokenPattern | str) -> None:
    validate_patterns([rule(pattern)])


@pytest.mark.parametrize(
    "pattern",
    [
        [{"LOWR": "widget"}],  # a misspelt attribute would otherwise match nothing, silently
        [{"LOWER": "widget", "OP": "%"}],
        [{"LOWER": {"IN": "widget"}}],
        [{"LOWER": 5}],
        [{"IS_DIGIT": "yes"}],
        [{"LENGTH": {">=": "two"}}],
        [{"TEXT": {"REGEX": "("}}],
        [{"TEXT": {"REGEX": "[a-"}}],
    ],
)
def test_a_malformed_token_pattern_is_rejected(pattern: TokenPattern) -> None:
    with pytest.raises(InvalidPattern, match="spaCy rejected the patterns"):
        validate_patterns([rule(pattern)])


def test_one_bad_pattern_among_good_ones_rejects_the_ruleset_and_is_named() -> None:
    patterns = [rule("Widget Pro"), rule([{"LOWER": "ok"}]), rule([{"LOWR": "oops"}], "GADGET")]
    with pytest.raises(InvalidPattern) as caught:
        validate_patterns(patterns)
    assert "GADGET" in str(caught.value) and "'2'" in str(caught.value), (
        "the message names the label and the position of the pattern spaCy refused"
    )


def test_the_rejection_message_is_one_short_line() -> None:
    with pytest.raises(InvalidPattern) as caught:
        validate_patterns([rule([{"LOWR": "x" * 150, "UPPR": "y" * 150, "OP": "%"}])])
    message = str(caught.value)
    assert "\n" not in message and len(message) <= 340
    assert caught.value.__cause__ is None, "spaCy's own traceback is not chained into the answer"


@pytest.mark.parametrize(
    ("length", "accepted"),
    [(MAX_REGEX_CHARS - 1, True), (MAX_REGEX_CHARS, True), (MAX_REGEX_CHARS + 1, False)],
)
def test_a_regular_expression_may_be_as_long_as_the_limit_and_no_longer(
    length: int, accepted: bool
) -> None:
    pattern = [rule([{"TEXT": {"REGEX": "a" * length}}])]
    if accepted:
        validate_patterns(pattern)
    else:
        with pytest.raises(InvalidPattern, match="pattern 0: regular expression longer than 200"):
            validate_patterns(pattern)


@pytest.mark.parametrize(
    "token",
    [
        {"TEXT": {"NOT_IN": [{"REGEX": "b" * 300}]}},
        {"_": {"custom": {"REGEX": "c" * 300}}},
        {"LOWER": {"REGEX": "d" * 300}, "OP": "+"},
    ],
)
def test_a_long_regular_expression_is_found_however_deeply_it_is_nested(
    token: dict[str, object],
) -> None:
    with pytest.raises(InvalidPattern, match="pattern 1: regular expression longer"):
        validate_patterns([rule("fine"), rule([{"LOWER": "ok"}, token])])


def test_a_phrase_may_be_as_long_as_the_limit_and_no_longer() -> None:
    validate_patterns([rule("x" * MAX_REGEX_CHARS)])
    with pytest.raises(InvalidPattern, match="pattern 0: phrase longer than 200"):
        validate_patterns([rule("x" * (MAX_REGEX_CHARS + 1))])


def test_a_long_plain_value_that_is_not_a_regular_expression_is_allowed() -> None:
    validate_patterns([rule([{"LOWER": {"IN": ["w" * 300, "REGEX"]}}])])


def test_a_ruleset_may_hold_as_many_patterns_as_the_limit_and_no_more() -> None:
    validate_patterns([rule("a")] * MAX_PATTERNS)
    with pytest.raises(InvalidPattern, match="at most 2000 patterns"):
        validate_patterns([rule("a")] * (MAX_PATTERNS + 1))


def test_the_size_limit_is_checked_before_any_pattern_is_looked_at() -> None:
    too_many = [rule([{"LOWR": "bad"}])] * (MAX_PATTERNS + 1)
    with pytest.raises(InvalidPattern, match="at most 2000 patterns"):
        validate_patterns(too_many)


def test_regex_strings_yields_each_expression_once_in_document_order() -> None:
    pattern: object = [
        {"TEXT": {"REGEX": "first"}},
        {"LOWER": {"IN": ["REGEX", "plain"]}, "OP": "?"},
        {"_": {"a": [{"REGEX": "second"}, {"REGEX": 5}, {"x": {"REGEX": "third"}}]}},
    ]
    assert list(regex_strings(pattern)) == ["first", "second", "third"]
    assert list(regex_strings("REGEX")) == [] and list(regex_strings(None)) == []
