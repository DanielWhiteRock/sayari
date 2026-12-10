"""Environment-based configuration."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

SPACY_DEFAULT_TYPES = frozenset(
    {
        "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART",
        "LAW", "LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL",
        "CARDINAL",
        "MISC",  # capitalised words the model missed, offered to the LLM as candidates
    }
)  # fmt: skip

Positive = Annotated[int, Field(gt=0)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    database_url: str
    llm_provider: Literal["anthropic", "claude_cli", "stub"] = "stub"
    anthropic_api_key: SecretStr | None = None
    admin_api_token: SecretStr | None = None
    judge_model: str = "claude-opus-5-5"

    max_body_bytes: Positive = 10_485_760
    part_max_chars: Positive = 100_000
    context_max_chars: Positive = 500
    extraction_concurrency: Positive = 2
    classification_concurrency: Positive = 3
    lease_seconds: Positive = 15
    heartbeat_seconds: Positive = 5
    poll_seconds: float = Field(default=1.0, gt=0)
    job_max_attempts: Positive = 5
    llm_retry_budget: Positive = 3
    stub_delay_ms: int = Field(default=0, ge=0)
    extracted_types: Annotated[frozenset[str], NoDecode] = SPACY_DEFAULT_TYPES

    seeds_dir: Path = Path("seeds")
    eval_reports_dir: Path = Path("eval_reports")
    # JSON lines per process (api.log, orchestrator.log, worker.log)
    log_dir: Path = Path("logs")
    # A copy of every request body, kept until its run is processed. Holds document
    # text, so it is private (0700) and never inside the log folder.
    requests_dir: Path = Path("requests")

    @field_validator("extracted_types", mode="before")
    @classmethod
    def split_comma_list(cls, value: object) -> object:
        if isinstance(value, str):
            return frozenset(item.strip() for item in value.split(",") if item.strip())
        return value


class JudgeSettings(BaseSettings):
    """The document judge of the end-to-end evaluation. Needs no database."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    judge_model: str = "claude-opus-5-5"
    # A document is correct when its judge score is at least this.
    judge_correct_from: float = Field(default=0.9, gt=0, le=1)
