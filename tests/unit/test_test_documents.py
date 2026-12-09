"""The three demo documents have the sizes the assignment asks for."""

from functools import cache
from pathlib import Path

from docpipe.domain.entities import ExtractedEntity
from tests.support.nlp import part, seeded_spacy_extractor

DOCUMENTS = Path(__file__).resolve().parents[2] / "data" / "documents"
EXAMPLE = "John Smith works at Acme Corp, located at 123 Main St."


def read(name: str) -> str:
    return (DOCUMENTS / f"{name}.txt").read_text(encoding="utf-8")


@cache
def entities(name: str) -> tuple[ExtractedEntity, ...]:
    return tuple(seeded_spacy_extractor().extract(part(read(name))))


def test_document_entity_counts() -> None:
    assert 5 <= len(entities("small")) <= 10
    assert 20 <= len(entities("medium")) <= 50
    assert len(entities("large")) >= 100


def test_small_document_contains_the_assignment_example() -> None:
    assert EXAMPLE in read("small")
    found = {item.text: item.nlp_entity_type for item in entities("small")}
    assert found["John Smith"] == "PERSON" and found["Acme Corp"] == "ORG"
    assert found["123 Main St"] == "ADDRESS"


def test_large_document_has_several_pages_and_every_band() -> None:
    found = entities("large")
    assert max(item.page_number for item in found) >= 3
    assert {item.nlp_confidence.value for item in found} == {"high", "low", "review"}


def test_large_document_needs_enough_llm_calls_to_be_killed_mid_way() -> None:
    needing_llm = [item for item in entities("large") if item.nlp_confidence.value != "high"]
    assert len(needing_llm) >= 100


def test_documents_fit_in_one_part_and_have_no_nul_characters() -> None:
    for name in ("small", "medium", "large"):
        assert len(read(name)) < 100_000 and "\x00" not in read(name)
