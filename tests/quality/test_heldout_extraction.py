"""Extraction measured on the held-out web documents: the guard against overfitting.

The thirty documents in data/heldout were never part of the golden set. Each was
annotated blind and run once before any rule was changed for it. Rules learned from
them are general (see docs/ai-prompts.md), so the live ruleset must keep finding their
entities. No LLM is involved: candidates the classifier would later reject as
NOT_ENTITY count against precision here, which is why its floor is lower than recall's.
"""

import json
from pathlib import Path

import pytest

from docpipe.application.evaluation.scorers import CaseMatch, f1_of
from docpipe.domain.config_models import GoldenCase, Ruleset
from docpipe.domain.entities import DocumentPart
from docpipe.domain.golden import validate_golden_case
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.seeds.loader import read_seed_files
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES

ROOT = Path(__file__).resolve().parents[2]
HELDOUT = ROOT / "data" / "heldout"
Counts = tuple[int, int, int]  # hits, extra, missed


def cases() -> dict[str, GoldenCase]:
    raw = json.loads((HELDOUT / "extraction_cases.json").read_text(encoding="utf-8"))
    return {
        item["document"]: GoldenCase.model_validate(
            {key: value for key, value in item.items() if key != "document"}
        )
        for item in raw
    }


@pytest.fixture(scope="module")
def counts() -> dict[str, Counts]:
    files = read_seed_files(ROOT / "seeds")
    ruleset = Ruleset(version=files.ruleset_version, patterns=files.patterns)
    extractor = SpacyExtractor(ruleset, SPACY_DEFAULT_TYPES)
    result: dict[str, Counts] = {}
    for name, case in cases().items():
        part = DocumentPart(text=case.text, base_offset=0, first_page=1, first_sentence=1)
        match = CaseMatch(case, extractor.extract(part))
        result[name] = (len(match.hits), len(match.extra), len(match.missed))
    return result


def test_the_heldout_set_is_thirty_well_formed_documents() -> None:
    held = cases()
    assert len(held) == 30
    assert {path.stem for path in (HELDOUT / "documents").glob("*.txt")} == set(held)
    for case in held.values():
        validate_golden_case(case)


def test_the_cases_are_in_step_with_the_documents() -> None:
    for name, case in cases().items():
        text = (HELDOUT / "documents" / f"{name}.txt").read_text(encoding="utf-8")
        assert case.text == text, f"{name}: rebuild with scripts/build_heldout_cases.py"


def test_the_heldout_set_shares_no_document_with_the_golden_set() -> None:
    golden = {
        path.read_text(encoding="utf-8")[:200]
        for path in (ROOT / "data" / "golden" / "documents").glob("*.txt")
    }
    assert not golden & {case.text[:200] for case in cases().values()}


def test_extraction_generalises_to_documents_it_was_not_tuned_on(
    counts: dict[str, Counts],
) -> None:
    hits = sum(item[0] for item in counts.values())
    extra = sum(item[1] for item in counts.values())
    missed = sum(item[2] for item in counts.values())
    precision, recall, f1 = f1_of(hits, extra, missed)
    assert recall >= 0.94, f"recall {recall:.3f}"
    assert precision >= 0.86, f"precision {precision:.3f}"
    assert f1 >= 0.90, f"F1 {f1:.3f}"


def test_no_single_heldout_document_collapses(counts: dict[str, Counts]) -> None:
    weak = {name: f1_of(*item)[2] for name, item in counts.items() if f1_of(*item)[2] < 0.6}
    assert not weak, f"documents under F1 0.60: {weak}"


def test_every_genre_is_found_at_least_nine_times_in_ten(counts: dict[str, Counts]) -> None:
    by_genre: dict[str, list[int]] = {}
    for name, (hits, _, missed) in counts.items():
        totals = by_genre.setdefault(name.split("_")[1], [0, 0])
        totals[0] += hits
        totals[1] += hits + missed
    recalls = {genre: found / total for genre, (found, total) in by_genre.items()}
    assert len(recalls) >= 6
    assert all(value >= 0.9 for value in recalls.values()), recalls
