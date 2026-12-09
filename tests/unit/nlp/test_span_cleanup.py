"""Tidying the statistical model's spans into clean tokens."""

import pytest

from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.span_cleanup import clean_spans


def cleaned(text: str, label: str, whole: str | None = None) -> list[tuple[str, str]]:
    """Clean one span covering `text` (inside `whole` if given) and return (text, label)."""
    document = whole or text
    start = document.index(text)
    spans = clean_spans(document, [RawSpan(start=start, end=start + len(text), label=label)])
    return [(document[span.start : span.end], span.label) for span in spans]


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("the Curie Institute", "ORG", "Curie Institute"),
        ("the Eiffel Tower", "FAC", "Eiffel Tower"),
        ("the 1880s", "DATE", "1880s"),
        ("a 12% rise", "PERCENT", "12% rise"),
        ("Tel Aviv's", "GPE", "Tel Aviv"),
        ("Theodor Herzl’s", "PERSON", "Theodor Herzl"),  # noqa: RUF001
        ("more than 30,000", "CARDINAL", "30,000"),
        ("over 2.5 million", "CARDINAL", "2.5 million"),
        ("roughly 7,500", "CARDINAL", "7,500"),
        ("at least $5 million", "MONEY", "$5 million"),
        ("nearly 40%", "PERCENT", "40%"),
        ("early April 1917", "DATE", "April 1917"),
        ("about 3 km", "QUANTITY", "3 km"),
        ("Thereza Ltd", "ORG", "Thereza Ltd"),
        ("Anna", "PERSON", "Anna"),
        ("Over the Rainbow", "WORK_OF_ART", "Over the Rainbow"),
        ("About Time Ltd", "ORG", "About Time Ltd"),
    ],
)
def test_articles_possessives_and_number_modifiers_are_trimmed(
    raw: str, label: str, expected: str
) -> None:
    assert cleaned(raw, label, whole=f"He saw {raw} there.") == [(expected, label)]


def test_a_year_range_becomes_two_dates() -> None:
    assert cleaned("1887 to 1889", "DATE") == [("1887", "DATE"), ("1889", "DATE")]
    assert cleaned("1990 and 1995", "DATE") == [("1990", "DATE"), ("1995", "DATE")]
    assert cleaned("12 to 14 May 2025", "DATE") == [("12 to 14 May 2025", "DATE")]


@pytest.mark.parametrize("vague", ["today", "annually", "the year before", "recently"])
def test_dates_that_name_no_date_are_dropped(vague: str) -> None:
    assert cleaned(vague, "DATE") == []


@pytest.mark.parametrize(
    "real",
    ["Thursday", "March", "three years", "2011", "7 November 1867", "seven days", "Q3 2024",
     "the 1880s", "a decade ago in 1999", "21st century"],
)  # fmt: skip
def test_dates_with_a_number_or_calendar_name_are_kept(real: str) -> None:
    assert len(cleaned(real, "DATE")) == 1


def test_a_span_that_trims_to_nothing_is_dropped_and_order_is_kept() -> None:
    text = "the and Tel Aviv's port in the 1990s"
    spans = [
        RawSpan(start=0, end=3, label="ORG"),
        RawSpan(start=8, end=18, label="GPE"),
        RawSpan(start=27, end=36, label="DATE"),
    ]
    result = clean_spans(text, spans)
    assert [(text[s.start : s.end], s.label) for s in result] == [
        ("Tel Aviv", "GPE"), ("1990s", "DATE"),
    ]  # fmt: skip


def test_a_capitalised_the_inside_a_sentence_belongs_to_the_name() -> None:
    whole = "A report published in The New York Times said so. The Eiffel Tower is tall."
    assert cleaned("The New York Times", "ORG", whole) == [("The New York Times", "ORG")]
    assert cleaned("The Eiffel Tower", "FAC", whole) == [("Eiffel Tower", "FAC")]
    assert cleaned("The Hague", "GPE", "The Hague is a city.") == [("Hague", "GPE")]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("World War I.", "World War I"),
        ("Tel Aviv.", "Tel Aviv"),
        ("Acme Inc.", "Acme Inc."),
        ("Smith & Co.", "Smith & Co."),
        ("the U.S.", "U.S."),
        ("Washington D.C.", "Washington D.C."),
        ("John Smith Jr.", "John Smith Jr."),
    ],
)
def test_a_sentence_final_period_is_not_part_of_the_entity(raw: str, expected: str) -> None:
    assert cleaned(raw, "ORG", whole=f"It was {raw} Then more.") == [(expected, "ORG")]


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("age 18", "DATE", "18"),
        ("aged 78", "DATE", "78"),
        ("Mr. Fogg", "PERSON", "Fogg"),
        ("Dr Jane Goodall", "PERSON", "Jane Goodall"),
        ("President Nelson Mandela", "PERSON", "Nelson Mandela"),
        ("Lord Byron", "PERSON", "Lord Byron"),
        ("Pope Leo XIV", "PERSON", "Pope Leo XIV"),
        ("President Bank", "ORG", "President Bank"),
    ],
)
def test_lead_words_that_are_not_the_entity_are_dropped(
    raw: str, label: str, expected: str
) -> None:
    assert cleaned(raw, label, whole=f"It was {raw} then.") == [(expected, label)]


@pytest.mark.parametrize(
    "phrase",
    ["last year", "next month", "this week", "the following year", "the previous decade",
     "the following few years", "past Friday", "this summer"],
)  # fmt: skip
def test_relative_dates_are_dates(phrase: str) -> None:
    bare = phrase.removeprefix("the ")
    assert cleaned(phrase, "DATE", whole=f"It grew {phrase} again.") == [(bare, "DATE")]


@pytest.mark.parametrize("phrase", ["today", "recently", "the time", "years", "the modern era"])
def test_words_that_name_no_date_are_still_dropped(phrase: str) -> None:
    assert cleaned(phrase, "DATE", whole=f"It grew {phrase} again.") == []


def test_a_span_is_split_at_a_spaced_dash() -> None:
    em, en = "\u2014", "\u2013"
    whole = f"Read Contract Terms {em} Sports Illustrated, and Blue Jays {en} MLB.com today."
    first = cleaned(f"Contract Terms {em} Sports Illustrated", "ORG", whole)
    assert first == [("Contract Terms", "ORG"), ("Sports Illustrated", "ORG")]
    second = cleaned(f"Blue Jays {en} MLB.com", "ORG", whole)
    assert second == [("Blue Jays", "ORG"), ("MLB.com", "ORG")]
    years = f"1914{en}1918"
    assert cleaned(years, "DATE", f"It ran {years} then.") == [(years, "DATE")]


def test_a_span_does_not_run_across_a_parenthesis() -> None:
    whole = "At the mouth of the river Tagus (Tejo) it meets the sea near Acme (UK) Ltd."
    assert cleaned("river Tagus (Tejo", "LOC", whole) == [("Tagus", "LOC"), ("Tejo", "LOC")]
    assert cleaned("Acme (UK) Ltd", "ORG", whole) == [("Acme (UK) Ltd", "ORG")]


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("river Tagus", "LOC", "Tagus"),
        ("poet Lord Byron", "PERSON", "Lord Byron"),
        ("de Gaulle", "PERSON", "de Gaulle"),
        ("van der Waals", "PERSON", "van der Waals"),
        ("iPhone", "PRODUCT", "iPhone"),
        ("eBay Inc", "ORG", "eBay Inc"),
        ("three days", "DATE", "three days"),
    ],
)
def test_an_ordinary_lower_case_word_before_a_name_is_dropped(
    raw: str, label: str, expected: str
) -> None:
    assert cleaned(raw, label, whole=f"It was {raw} then.") == [(expected, label)]


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("a thousand years", "DATE", "a thousand years"),
        ("a hundred", "CARDINAL", "a hundred"),
        ("a dozen", "CARDINAL", "a dozen"),
        ("a 12% rise", "PERCENT", "12% rise"),
        ("the thousand", "CARDINAL", "thousand"),
    ],
)
def test_the_a_of_a_number_word_is_part_of_the_number(raw: str, label: str, expected: str) -> None:
    assert cleaned(raw, label, whole=f"It took {raw} then.") == [(expected, label)]


def test_a_span_never_crosses_a_line_break() -> None:
    whole = "Open Meeting: Advisory Board\n\nAgency: Treasury Department."
    assert cleaned("Advisory Board\n\nAgency", "ORG", whole) == [
        ("Advisory Board", "ORG"), ("Agency", "ORG"),
    ]  # fmt: skip


@pytest.mark.parametrize(
    "address", ["www.example.gov/cdab", "https://example.org/a_b", "example.com/path", "a@b.org"]
)
def test_web_and_mail_addresses_are_not_entities(address: str) -> None:
    assert cleaned(address, "ORG", whole=f"See {address} for more.") == []


def test_a_site_named_like_a_company_is_kept() -> None:
    assert cleaned("MLB.com", "ORG", whole="It ran on MLB.com today.") == [("MLB.com", "ORG")]


def test_a_time_range_becomes_two_times() -> None:
    whole = "Held from 2:00 p.m. to 4:00 p.m. Eastern Time on Wednesday, for 2 to 3 hours."
    assert cleaned("2:00 p.m. to 4:00 p.m. Eastern Time", "TIME", whole) == [
        ("2:00 p.m.", "TIME"), ("4:00 p.m. Eastern Time", "TIME"),
    ]  # fmt: skip
    assert cleaned("2 to 3 hours", "TIME", whole) == [("2 to 3 hours", "TIME")]
