# Annotation guidelines

How the expected entities of a document are written down. The same rules are used for the
golden documents (`data/golden/annotations`) and the held-out documents
(`data/heldout/annotations`). Annotations are written from the document alone, before the
system's output for that document is looked at.

## File format

One file per document, same name as the document. One entity per line, **in the order the
entities appear in the document**, every occurrence on its own line (a name that appears
three times gets three lines):

    text | TYPE | ALT,ALT | ?

- `text` — the exact characters of the entity as they appear in the document.
- `TYPE` — the best label from the list below.
- `ALT,ALT` — optional: other labels that are also defensible for this occurrence.
- `?` — optional mark: reasonable annotators could disagree whether this is an entity at
  all. A system is neither rewarded nor punished for it.

## Labels

| Label | Meaning |
|---|---|
| PERSON | People, real or fictional, including a bare surname or first name |
| ORG | Companies, agencies, institutions, teams, bands, political parties |
| GPE | Countries, cities, states, provinces |
| LOC | Other places: mountains, rivers, seas, regions, continents, neighbourhoods |
| FAC | Buildings, airports, bridges, streets, stadiums, monuments |
| NORP | Nationalities, religious and political groups ("French", "Buddhist") |
| EVENT | Named wars, battles, tournaments, elections, disasters |
| WORK_OF_ART | Titles of books, songs, films, papers |
| LAW | Named laws, treaties, legal documents |
| LANGUAGE | A named language |
| PRODUCT | Named products, vehicles, software, models |
| DATE | Absolute or relative dates and periods ("7 November 1867", "2024", "last year") |
| TIME | Times of day, durations shorter than a day |
| MONEY | Amounts of money, with the currency and the unit ("$1.2 million") |
| PERCENT | Percentages, with the sign or word |
| QUANTITY | Measurements with a unit ("330 metres") |
| ORDINAL | "first", "3rd" |
| CARDINAL | Any other number, as digits or words |
| ADDRESS | Postal addresses |

## Span rules

1. **Every number is an entity.** A number belongs to exactly one entity: a date, an
   amount, a measurement, a percentage, an ordinal, or else CARDINAL.
2. No leading article ("the Eiffel Tower" → `Eiffel Tower`), unless a capitalised article
   is part of a title inside a sentence ("in The New York Times").
3. No trailing possessive ("Toyota's" → `Toyota`) and no surrounding punctuation or quotes.
4. No titles or roles ("President Nelson Mandela" → `Nelson Mandela`, "Mr. Fogg" → `Fogg`).
   Honorifics that are part of how a person is always named stay ("Pope Leo XIV").
5. Take the longest name: "Toronto Blue Jays" is one ORG, not a GPE plus an ORG.
6. Numbers without approximators ("more than 30,000" → `30,000`); a range is two entities
   ("1887 to 1889" → `1887`, `1889`).
7. A date takes the whole expression ("10 December 1815", "the 1990s" → `1990s`).
8. Vague time words that name no date ("today", "recently", "now") are not entities.
9. Common nouns are not entities ("the company", "the city", "the president").
10. Mark with `?` anything a careful reader could argue either way: version numbers,
    identifiers inside URLs, section numbers, generic eras ("the modern era"), number words
    used as pronouns ("one of the").
