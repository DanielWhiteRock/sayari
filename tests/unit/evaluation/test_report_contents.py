"""What goes into an evaluation report: the fingerprint, the failures and the verdicts.

A researcher reads the failures to decide what to change next, and the fingerprint to
know whether two reports were scored on the same golden set.
"""

import json
import random
from uuid import UUID, uuid4

from docpipe.application.evaluation.report import (
    classification_failures,
    extraction_failures,
    golden_fingerprint,
    verdict_rows,
)
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.evaluation import JudgeVerdict
from tests.support.evaluation import classification_case, entity, extraction_case, outcome


def with_id(case: GoldenCase, number: int) -> GoldenCase:
    return case.model_copy(update={"id": UUID(int=number)})


def golden() -> list[GoldenCase]:
    return [
        with_id(extraction_case([0, 1]), 1),
        with_id(extraction_case([2], "ORG"), 2),
        with_id(classification_case("Acme", "ORG", "COMPANY"), 3),
        with_id(classification_case("Paris", "GPE", "GPE"), 4),
    ]


def test_the_fingerprint_is_a_sha256_that_ignores_the_order_of_the_cases() -> None:
    cases = golden()
    fingerprint = golden_fingerprint(cases)
    assert len(fingerprint) == 64 and int(fingerprint, 16) >= 0
    rng = random.Random(5)
    for _ in range(10):
        rng.shuffle(cases)
        assert golden_fingerprint(cases) == fingerprint


def test_the_fingerprint_changes_when_a_case_is_added_removed_or_relabelled() -> None:
    cases = golden()
    fingerprint = golden_fingerprint(cases)
    relabelled = cases[2].model_copy(
        update={"expected": {**cases[2].expected, "classification": "PRODUCT"}}
    )
    variants = {
        "added": [*cases, with_id(classification_case("Bolt", "ORG", "COMPANY"), 5)],
        "removed": cases[:-1],
        "relabelled": [*cases[:2], relabelled, cases[3]],
        "another case under a new id": [*cases[:3], with_id(cases[3], 99)],
        "empty": [],
    }
    seen = {name: golden_fingerprint(variant) for name, variant in variants.items()}
    assert fingerprint not in seen.values()
    assert len(set(seen.values())) == len(seen), "each change gives its own fingerprint"


def test_the_fingerprint_does_not_depend_on_key_order_inside_expected() -> None:
    case = golden()[2]
    reordered = case.model_copy(update={"expected": dict(reversed(case.expected.items()))})
    assert golden_fingerprint([reordered]) == golden_fingerprint([case])


def test_the_fingerprint_tells_non_ascii_expectations_apart() -> None:
    first = with_id(classification_case("Zoë", "PERSON", "PERSON"), 7)
    second = with_id(classification_case("Zoe", "PERSON", "PERSON"), 7)
    assert golden_fingerprint([first]) != golden_fingerprint([second])


def test_extraction_failures_list_only_the_cases_that_went_wrong_with_both_sides() -> None:
    perfect, missed, extra = extraction_case([0]), extraction_case([1, 2]), extraction_case([3])
    outputs = [[entity(0)], [entity(1)], [entity(3), entity(7, "ORG")]]
    failures = extraction_failures([perfect, missed, extra], outputs)
    assert [item["case_id"] for item in failures] == [str(missed.id), str(extra.id)]
    assert failures[0] == {
        "stage": "extraction",
        "case_id": str(missed.id),
        "text": missed.text,
        "expected": [[12, 17, "PERSON", "Carol"]],
        "found": [],
    }
    assert failures[1]["expected"] == [] and failures[1]["found"] == [[42, 47, "ORG", "Hotel"]]


def test_a_wrong_label_on_the_right_span_is_not_an_extraction_failure() -> None:
    case = extraction_case([0])
    assert extraction_failures([case], [[entity(0, "ORG")]]) == []


def test_extraction_failures_can_be_written_as_json() -> None:
    failures = extraction_failures([extraction_case([0, 1])], [[entity(5)]])
    assert json.loads(json.dumps(failures)) == failures


def test_classification_failures_show_what_a_researcher_needs_to_fix_the_prompt() -> None:
    right = outcome("COMPANY", "COMPANY")
    wrong = outcome("COMPANY", "PERSON", tier=2, confidence=0.83)
    unanswered = outcome("GPE", None, tier=3)
    failures = classification_failures([right, wrong, unanswered])
    assert failures == [
        {
            "stage": "classification",
            "case_id": str(wrong.case.id),
            "text": "Acme signed the agreement.",
            "token": "Acme",
            "context": "ctx",
            "expected": "COMPANY",
            "predicted": "PERSON",
            "tier": 2,
            "confidence": 0.83,
            "reasoning": "because",
        },
        {
            "stage": "classification",
            "case_id": str(unanswered.case.id),
            "text": "Acme signed the agreement.",
            "token": "Acme",
            "context": "ctx",
            "expected": "GPE",
            "predicted": "UNKNOWN",
            "tier": 3,
            "confidence": None,
            "reasoning": None,
        },
    ]
    assert json.loads(json.dumps(failures)) == failures


def test_an_expected_unknown_left_unanswered_is_not_listed_as_a_failure() -> None:
    assert classification_failures([outcome("UNKNOWN", None)]) == []


def test_verdict_rows_pair_each_verdict_with_its_case_in_the_order_judged() -> None:
    first, second = outcome("COMPANY", "COMPANY"), outcome("COMPANY", "GPE")
    yes = JudgeVerdict(passed=True, score=5, rationale="Supported by the context.")
    no = JudgeVerdict(passed=False, score=2, rationale="A company, not a place.")
    rows = verdict_rows([(second, no), (first, yes)])
    assert rows == [
        {"case_id": str(second.case.id), "token": "Acme", "expected": "COMPANY",
         "predicted": "GPE", "passed": False, "score": 2, "rationale": "A company, not a place."},
        {"case_id": str(first.case.id), "token": "Acme", "expected": "COMPANY",
         "predicted": "COMPANY", "passed": True, "score": 5,
         "rationale": "Supported by the context."},
    ]  # fmt: skip
    assert verdict_rows([]) == []


def test_cases_without_an_id_still_get_a_stable_fingerprint() -> None:
    unsaved = classification_case("Acme", "ORG", "COMPANY").model_copy(update={"id": None})
    assert golden_fingerprint([unsaved]) == golden_fingerprint([unsaved.model_copy()])
    assert golden_fingerprint([unsaved]) != golden_fingerprint([with_id(unsaved, uuid4().int)])
