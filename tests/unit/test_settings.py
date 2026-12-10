"""Settings come from the environment and default to the documented values."""

import pytest
from pydantic import ValidationError

from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES, JudgeSettings, Settings


def settings(**env: str) -> Settings:
    return Settings(_env_file=None, database_url="postgresql+psycopg://x", **env)  # type: ignore[arg-type]


def test_documented_defaults() -> None:
    cfg = settings()
    assert cfg.max_body_bytes == 10_485_760
    assert cfg.part_max_chars == 100_000
    assert cfg.context_max_chars == 500
    assert cfg.extraction_concurrency == 2
    assert cfg.classification_concurrency == 3
    assert cfg.lease_seconds == 15
    assert cfg.heartbeat_seconds == 5
    assert cfg.poll_seconds == 1
    assert cfg.job_max_attempts == 5
    assert cfg.llm_retry_budget == 3
    assert cfg.stub_delay_ms == 0
    assert cfg.llm_provider == "stub", "the stack runs without a key out of the box"


def test_extracted_types_default_to_the_spacy_labels_and_the_candidate_type() -> None:
    assert settings().extracted_types == SPACY_DEFAULT_TYPES
    assert len(SPACY_DEFAULT_TYPES - {"MISC"}) == 18 and {"ORG", "MISC"} <= SPACY_DEFAULT_TYPES


def test_values_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://env")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.setenv("LEASE_SECONDS", "3")
    monkeypatch.setenv("EXTRACTED_TYPES", "PERSON, ORG")
    cfg = Settings(_env_file=None)
    assert cfg.database_url == "postgresql+psycopg://env"
    assert cfg.llm_provider == "stub" and cfg.lease_seconds == 3
    assert cfg.extracted_types == frozenset({"PERSON", "ORG"})


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        settings(llm_provider="openai")


def test_database_url_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_secrets_are_not_shown_in_repr() -> None:
    cfg = settings(anthropic_api_key="sk-secret-value", admin_api_token="admin-secret")
    assert "sk-secret-value" not in repr(cfg) and "admin-secret" not in repr(cfg)
    assert cfg.anthropic_api_key is not None
    assert cfg.anthropic_api_key.get_secret_value() == "sk-secret-value"


@pytest.mark.parametrize("field", ["lease_seconds", "part_max_chars", "job_max_attempts"])
def test_limits_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError):
        settings(**{field: "0"})


def test_the_judge_threshold_defaults_to_090_and_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert JudgeSettings(_env_file=None).judge_correct_from == 0.9
    monkeypatch.setenv("JUDGE_CORRECT_FROM", "0.95")
    monkeypatch.setenv("JUDGE_MODEL", "claude-sonnet-5-5")
    judge = JudgeSettings(_env_file=None)
    assert (judge.judge_correct_from, judge.judge_model) == (0.95, "claude-sonnet-5-5")


@pytest.mark.parametrize("value", ["0", "-0.1", "1.01", "high"])
def test_a_judge_threshold_outside_zero_to_one_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("JUDGE_CORRECT_FROM", value)
    with pytest.raises(ValidationError):
        JudgeSettings(_env_file=None)
