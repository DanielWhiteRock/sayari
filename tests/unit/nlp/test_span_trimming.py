# ruff: noqa: RUF001
"""Each trimming function on its own: what it removes, what it leaves, and where it stops.

`test_span_cleanup.py` shows the functions working together on typical model output. These
tests pin the edges of each one: a span that is nothing but the thing to remove, labels the
rule does not apply to, other alphabets, and positions at the ends of the text.
"""

from collections.abc import Callable

import pytest

from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.span_trimming import (
    from_the_number,
    trim,
    without_footnote,
    without_label_word,
    without_lead_noun,
    without_quotes,
    without_role_title,
)
from tests.support.nlp_extra import labelled, span_over

Trimmer = Callable[[str, RawSpan], RawSpan]
EVERY_TRIMMER: list[Trimmer] = [
    trim, without_role_title, without_footnote, without_label_word, from_the_number,
    without_quotes, without_lead_noun,
]  # fmt: skip


def applied(function: Trimmer, raw: str, label: str, whole: str | None = None) -> tuple[str, str]:
    """The text and label left of a span over `raw` (inside `whole` if given)."""
    document = whole or raw
    return labelled(document, [function(document, span_over(document, raw, label))])[0]


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        ("the", "ORG"),
        ("an", "GPE"),
        ("'s", "PERSON"),
        (".", "ORG"),
        ("about", "CARDINAL"),
        ("more than", "MONEY"),
        ("Dr.", "PERSON"),
        ("Mayor", "PERSON"),
        ("MP", "ORG"),
    ],
)
def test_a_span_that_is_only_the_thing_to_trim_is_returned_whole(raw: str, label: str) -> None:
    """Trimming never produces an empty span; dropping such a span is the filter's job."""
    assert applied(trim, raw, label, whole=f"He saw {raw} there") == (raw, label)


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("more than about 5", "CARDINAL", "5"),
        ("the more than 5", "CARDINAL", "5"),
        ("at least roughly $2 million", "MONEY", "$2 million"),
        ("the late 1990s", "DATE", "1990s"),
        ("James's", "PERSON", "James"),
        ("São Paulo's", "GPE", "São Paulo"),
        ("Zoë’s", "PERSON", "Zoë"),
        ("the\tUnion", "ORG", "Union"),
    ],
)
def test_trim_removes_every_layer_of_lead_words_and_the_possessive(
    raw: str, label: str, expected: str
) -> None:
    assert applied(trim, raw, label, whole=f"He saw {raw} there") == (expected, label)


def test_trim_reports_positions_in_the_document_not_in_the_span() -> None:
    text = "the Bank met the Bank's board"
    second = span_over(text, "the Bank's", "ORG")
    result = trim(text, second)
    assert (result.start, result.end) == (17, 21) and text[17:21] == "Bank"


@pytest.mark.parametrize("text", ["the Curie Institute", "Mr. Fogg's", "more than 30,000."])
def test_trim_works_on_a_span_that_is_the_whole_text(text: str) -> None:
    label = "CARDINAL" if text[-2].isdigit() else "PERSON"
    result = trim(text, RawSpan(start=0, end=len(text), label=label))
    assert 0 <= result.start < result.end <= len(text)
    assert text[result.start : result.end] in {"Curie Institute", "Fogg", "30,000"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Mr Fogg", "Fogg"),
        ("Chief Executive Officer Mary Barra", "Mary Barra"),
        ("Coach K", "K"),
        ("Dr. who", "Dr. who"),  # no capitalised name follows: not a title before a name
        ("Dr.Smith", "Dr.Smith"),
        ("MR. FOGG", "MR. FOGG"),
        ("Mayor", "Mayor"),
        ("Lady Gaga", "Lady Gaga"),
    ],
)
def test_a_role_title_is_removed_only_before_a_capitalised_name(raw: str, expected: str) -> None:
    assert applied(without_role_title, raw, "PERSON", f"Then {raw} spoke") == (expected, "PERSON")


@pytest.mark.parametrize("label", ["ORG", "WORK_OF_ART", "FAC", "PRODUCT", "MISC"])
def test_a_title_word_in_anything_but_a_person_is_part_of_the_name(label: str) -> None:
    for name in ["General Motors", "Mrs. Dalloway", "Captain Morgan", "Father Christmas"]:
        assert applied(without_role_title, name, label, f"It was {name} then") == (name, label)


@pytest.mark.parametrize("name", ["Élise Dupont", "Óscar Arias", "Şebnem Ferah"])
def test_a_role_title_is_removed_before_a_name_in_any_alphabet(name: str) -> None:
    raw = f"President {name}"
    assert applied(without_role_title, raw, "PERSON", f"Then {raw} spoke") == (name, "PERSON")


@pytest.mark.parametrize(
    "raw", ["Lieutenant Colonel Jane Doe", "Lt. Col. Jane Doe", "Prof. Dr. Jane Doe"]
)
def test_stacked_titles_are_all_removed(raw: str) -> None:
    assert applied(trim, raw, "PERSON", f"Then {raw} spoke") == ("Jane Doe", "PERSON")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Mather[a]", "Mather"),
        ("Mather.[12", "Mather"),
        ("Mather;[3]", "Mather"),
        ("AT&T &", "AT&T"),
        ("Smith &amp;", "Smith"),
        ("R&D", "R&D"),
        ("Mather[citation]", "Mather[citation]"),  # longer than a marker: left for a person
        ("[11]", "[11]"),  # nothing but the marker: not this function's call to drop it
    ],
)
def test_a_footnote_marker_or_dangling_ampersand_is_cut_from_the_end(
    raw: str, expected: str
) -> None:
    assert applied(without_footnote, raw, "ORG", f"As {raw} wrote") == (expected, "ORG")


def test_a_footnote_marker_inside_a_span_is_not_an_end_marker() -> None:
    text = "See Smith[2] and Jones for more"
    assert applied(without_footnote, "Smith[2] and Jones", "PERSON", text) == (
        "Smith[2] and Jones",
        "PERSON",
    )


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("invoice 48213", "ORG", ("48213", "CARDINAL")),
        ("No. 5", "ORG", ("5", "CARDINAL")),
        ("Room 12-14", "FAC", ("12-14", "CARDINAL")),
        ("Page 5", "PERSON", ("5", "CARDINAL")),
        ("Apollo 11", "PRODUCT", ("Apollo 11", "PRODUCT")),  # a name with a number
        ("Article 5", "LAW", ("Article 5", "LAW")),  # a legal reference is a name
        ("Invoice A12", "ORG", ("Invoice A12", "ORG")),  # an identifier, not a number
        ("Chapter 5 Verse", "ORG", ("Chapter 5 Verse", "ORG")),
        ("Chapter 5", "WORK_OF_ART", ("Chapter 5", "WORK_OF_ART")),  # may be a title
        ("Invoice 48213", "MONEY", ("Invoice 48213", "MONEY")),
    ],
)
def test_a_label_word_and_its_number_taken_for_a_name_is_just_the_number(
    raw: str, label: str, expected: tuple[str, str]
) -> None:
    assert applied(without_label_word, raw, label, f"See {raw} now") == expected


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("record $1.5 billion", "MONEY", "$1.5 billion"),
        ("a record €5", "MONEY", "€5"),
        ("total of 5", "CARDINAL", "5"),
        ("some twenty 5", "CARDINAL", "some twenty 5"),  # the lead words hold a number
        ("record 2024", "DATE", "record 2024"),  # dates are trimmed by their own rules
        ("Record 5", "CARDINAL", "Record 5"),  # a capitalised word may be a name
        ("5 total", "CARDINAL", "5 total"),
        ("record £3", "PERSON", "record £3"),
    ],
)
def test_a_number_starts_at_its_first_digit_or_currency_sign(
    raw: str, label: str, expected: str
) -> None:
    assert applied(from_the_number, raw, label, f"It hit {raw} today") == (expected, label)


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ('"9"', "CARDINAL", "9"),
        ("“1990s”", "DATE", "1990s"),
        ("’90s", "DATE", "90s"),
        ("5'11\"", "QUANTITY", "5'11"),  # a quote inside the number is not a closing quote
        ("'", "CARDINAL", "'"),
        ("O'Clock 5", "TIME", "O'Clock 5"),
        ("'9 Lives'", "WORK_OF_ART", "'9 Lives'"),  # a title keeps its quotes
    ],
)
def test_quotes_around_a_number_are_removed_and_those_inside_kept(
    raw: str, label: str, expected: str
) -> None:
    assert applied(without_quotes, raw, label, f"It was {raw} then") == (expected, label)


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("rock band Queen", "ORG", "Queen"),
        ("città Roma", "GPE", "Roma"),
        ("physicist Marie Curie-Skłodowska", "PERSON", "Marie Curie-Skłodowska"),
        ("river tagus", "LOC", "river tagus"),  # no capitalised word: nothing says it is a name
        ("river", "LOC", "river"),
        ("of England", "GPE", "of England"),
        ("river Tagus", "WORK_OF_ART", "river Tagus"),  # a title may begin in lower case
        ("al-Qaeda", "ORG", "al-Qaeda"),
    ],
)
def test_lower_case_lead_words_are_dropped_only_before_a_capitalised_name(
    raw: str, label: str, expected: str
) -> None:
    assert applied(without_lead_noun, raw, label, f"It was {raw} then") == (expected, label)


def test_lead_words_joined_by_and_are_dropped_together() -> None:
    raw = "poet and painter Blake"
    assert applied(without_lead_noun, raw, "PERSON", f"The {raw} died") == ("Blake", "PERSON")


@pytest.mark.parametrize("function", EVERY_TRIMMER, ids=lambda f: str(f.__name__))
def test_a_trimmer_never_moves_a_span_outside_its_own_range(function: Trimmer) -> None:
    text = "‘Mr. Fogg’s’ 12%[1] record — the poet Byron & Section 5 “more than 30” café.[2]"
    for start in range(len(text)):
        for end in range(start + 1, min(len(text), start + 24) + 1):
            for label in ("PERSON", "ORG", "CARDINAL", "DATE"):
                span = RawSpan(start=start, end=end, label=label)
                result = function(text, span)
                assert span.start <= result.start < result.end <= span.end, (span, result)


@pytest.mark.parametrize("function", EVERY_TRIMMER, ids=lambda f: str(f.__name__))
def test_a_trimmer_has_nothing_left_to_do_on_its_own_result(function: Trimmer) -> None:
    text = "the Hague's Mr. Fogg, about 5 'n' the river poet Byron[1] on Page No. 7."
    for start in range(len(text)):
        for end in range(start + 1, min(len(text), start + 24) + 1):
            if text[start] == " " or text[end - 1] == " ":
                continue
            for label in ("PERSON", "GPE", "CARDINAL"):
                once = function(text, RawSpan(start=start, end=end, label=label))
                assert function(text, once) == once, (text[start:end], label, once)
