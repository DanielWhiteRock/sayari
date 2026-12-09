"""The committed seed files meet the design's content requirements."""

import json
from pathlib import Path

SEEDS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "seeds"


def load(name: str) -> dict[str, object]:
    return json.loads((SEEDS / name).read_text())  # type: ignore[no-any-return]


def patterns() -> list[dict[str, object]]:
    return load("entity_ruler_patterns.json")["patterns"]  # type: ignore[return-value]


def has(label: str, confidence: str) -> bool:
    return any(p["label"] == label and p["confidence"] == confidence for p in patterns())


def test_seed_ruleset_has_address_pattern_marked_review() -> None:
    assert has("ADDRESS", "review")


def test_seed_ruleset_has_high_confidence_company_money_percent_and_date() -> None:
    assert has("ORG", "high") and has("MONEY", "high")
    assert has("PERCENT", "high") and has("DATE", "high")


def test_seed_ruleset_has_low_confidence_number_catch_all() -> None:
    assert has("CARDINAL", "low")
    assert not has("CARDINAL", "high")


def test_golden_set_sizes_and_assignment_example() -> None:
    cases: list[dict[str, object]] = load("golden_set.json")["cases"]  # type: ignore[assignment]
    extraction = [case for case in cases if case["target_stage"] == "extraction"]
    classification = [case for case in cases if case["target_stage"] == "classification"]
    assert len(extraction) >= 20 and len(classification) >= 30
    example = "John Smith works at Acme Corp, located at 123 Main St."
    assert any(case["text"] == example for case in extraction)


def test_golden_extraction_offsets_slice_back_to_the_entity_text() -> None:
    cases: list[dict[str, object]] = load("golden_set.json")["cases"]  # type: ignore[assignment]
    for case in cases:
        if case["target_stage"] != "extraction":
            continue
        text = str(case["text"])
        for entity in case["expected"]["entities"]:  # type: ignore[index]
            assert text[entity["char_start"] : entity["char_end"]] == entity["text"]


def test_golden_classification_cases_use_known_categories() -> None:
    from docpipe.domain.enums import Category

    cases: list[dict[str, object]] = load("golden_set.json")["cases"]  # type: ignore[assignment]
    for case in cases:
        if case["target_stage"] == "classification":
            expected: dict[str, str] = case["expected"]  # type: ignore[assignment]
            assert expected["classification"] in {c.value for c in Category}
            assert expected["token"] in str(case["text"])


def test_thresholds_file_has_the_starting_values() -> None:
    thresholds = load("eval_thresholds.json")
    assert thresholds == {
        "extraction_f1": 0.80,
        "classification_accuracy": 0.85,
        "high_band_precision": 0.98,
        "judge_min_agreement": 0.80,
        "judge_min_pass_rate": 0.80,
    }


def test_prompts_include_classifier_and_judge_with_data_boundary() -> None:
    prompts: list[dict[str, str]] = load("prompts.json")["prompts"]  # type: ignore[assignment]
    by_name = {prompt["name"]: prompt for prompt in prompts}
    assert by_name["classify_v1"]["kind"] == "classification"
    assert by_name["judge_v1"]["kind"] == "judge"
    assert "<document_data>" in by_name["classify_v1"]["template"]
    assert "UNKNOWN" in by_name["classify_v1"]["template"]
