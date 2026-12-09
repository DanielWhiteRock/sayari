"""Enum values are part of the database and API contract; pin them."""

from docpipe.domain.enums import (
    Category,
    ConfigStatus,
    ContextScope,
    JobStatus,
    LlmOutcome,
    NlpConfidence,
    PromptKind,
    RunStatus,
    Stage,
    TokenStatus,
)

SPACY_DEFAULT_LABELS = {
    "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART",
    "LAW", "LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL",
}  # fmt: skip


def values(enum: type) -> set[str]:
    return {member.value for member in enum}  # type: ignore[attr-defined]


def test_category_has_twenty_labels_and_the_not_entity_decision() -> None:
    assert len(Category) == 21
    labels = values(Category) - {"NOT_ENTITY"}
    assert len(labels) == 20 and "UNKNOWN" in labels


def test_category_covers_every_spacy_label_except_org() -> None:
    assert SPACY_DEFAULT_LABELS - {"ORG"} <= values(Category)


def test_org_is_named_company() -> None:
    assert "ORG" not in values(Category)
    assert Category.COMPANY.value == "COMPANY"


def test_category_adds_address_and_unknown() -> None:
    assert {"ADDRESS", "UNKNOWN"} <= values(Category)


def test_stage_values() -> None:
    assert values(Stage) == {"extraction", "classification"}


def test_run_status_values() -> None:
    expected = {"pending", "extracting", "classifying", "completed", "failed", "superseded"}
    assert values(RunStatus) == expected


def test_job_status_values() -> None:
    assert values(JobStatus) == {"pending", "running", "succeeded", "failed", "cancelled"}


def test_token_status_values() -> None:
    assert values(TokenStatus) == {"pending", "classified", "needs_review", "failed"}


def test_confidence_band_values() -> None:
    assert values(NlpConfidence) == {"high", "low", "review"}


def test_context_scope_values() -> None:
    assert values(ContextScope) == {"none", "sentence", "paragraph", "section"}


def test_config_status_values() -> None:
    assert values(ConfigStatus) == {"draft", "active", "retired"}


def test_prompt_kind_values() -> None:
    assert values(PromptKind) == {"classification", "judge"}


def test_llm_outcome_values() -> None:
    expected = {"ok", "timeout", "rate_limited", "invalid_output", "refused", "error"}
    assert values(LlmOutcome) == expected


def test_enums_are_strings() -> None:
    assert Category.PERSON == "PERSON"
    assert f"{Stage.EXTRACTION}" == "extraction"
