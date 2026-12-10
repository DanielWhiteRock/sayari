"""The ten tables. Enum columns are text with a check constraint."""

from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID

from docpipe.domain import enums

metadata = MetaData()


def one_of(column: str, enum: type[StrEnum], table: str) -> CheckConstraint:
    """Check constraint restricting a text column to an enum's values."""
    allowed = ", ".join(f"'{member.value}'" for member in enum)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"ck_{table}_{column}")


def uuid_pk() -> Column[object]:
    return Column(
        "id", UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )


def timestamp(name: str, nullable: bool = False) -> Column[object]:
    return Column(name, DateTime(timezone=True), nullable=nullable)


def created_now() -> Column[object]:
    """A created_at column the database fills in."""
    return Column(
        "created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")
    )


documents = Table(
    "documents",
    metadata,
    Column("id", Text, primary_key=True),
    Column(
        "current_run_id",
        UUID(as_uuid=True),
        ForeignKey(
            "runs.id",
            deferrable=True,
            initially="DEFERRED",
            use_alter=True,
            name="fk_documents_current_run",
        ),
    ),
    timestamp("created_at"),
)

runs = Table(
    "runs",
    metadata,
    uuid_pk(),
    Column("document_id", Text, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
    Column("run_number", Integer, nullable=False),
    Column("source_text", Text, nullable=False),
    Column("text_sha256", Text, nullable=False),
    Column("size_bytes", BigInteger, nullable=False),
    Column("status", Text, nullable=False),
    Column("total_tokens", Integer),
    Column("processed_count", Integer, nullable=False, server_default="0"),
    Column("failed_count", Integer, nullable=False, server_default="0"),
    Column("ruleset_version", Integer, nullable=False),
    Column("ladder_version", Integer, nullable=False),
    timestamp("created_at"),
    timestamp("completed_at", nullable=True),
    UniqueConstraint("document_id", "run_number", name="uq_runs_document_run_number"),
    one_of("status", enums.RunStatus, "runs"),
    Index("ix_runs_document", "document_id"),
)

# One row per request: which file keeps its body, where it came from, which run it got.
requests = Table(
    "requests",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("document_id", Text, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("file_name", Text, nullable=False),
    Column("source", Text, nullable=False),
    timestamp("received_at"),
    timestamp("file_deleted_at", nullable=True),
    one_of("source", enums.RequestSource, "requests"),
    Index("ix_requests_run", "run_id"),
)

jobs = Table(
    "jobs",
    metadata,
    uuid_pk(),
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("stage", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("attempts", Integer, nullable=False, server_default="0"),
    Column("checkpoint", Integer),
    Column("lease_owner", Text),
    timestamp("lease_expires_at", nullable=True),
    timestamp("created_at"),
    timestamp("started_at", nullable=True),
    timestamp("ended_at", nullable=True),
    Column("last_error", Text),
    UniqueConstraint("run_id", "stage", name="uq_jobs_run_stage"),
    one_of("stage", enums.Stage, "jobs"),
    one_of("status", enums.JobStatus, "jobs"),
    Index(
        "ix_jobs_claimable",
        "status",
        "lease_expires_at",
        postgresql_where=text("status IN ('pending', 'running')"),
    ),
)

prompts = Table(
    "prompts",
    metadata,
    uuid_pk(),
    Column("name", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("version", Integer, nullable=False),
    Column("template", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("created_by", Text, nullable=False),
    created_now(),
    UniqueConstraint("name", "version", name="uq_prompts_name_version"),
    one_of("kind", enums.PromptKind, "prompts"),
    one_of("status", enums.ConfigStatus, "prompts"),
    Index("uq_prompts_one_active", "name", unique=True, postgresql_where=text("status = 'active'")),
)

llm_calls = Table(
    "llm_calls",
    metadata,
    uuid_pk(),
    Column("job_id", UUID(as_uuid=True), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False),
    Column("tier", Integer, nullable=False),
    Column("provider", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("prompt_id", UUID(as_uuid=True), ForeignKey("prompts.id"), nullable=False),
    Column("input_tokens", Integer, nullable=False),
    Column("output_tokens", Integer, nullable=False),
    Column("latency_ms", Integer, nullable=False),
    Column("outcome", Text, nullable=False),
    Column("error", Text),
    timestamp("created_at"),
    one_of("outcome", enums.LlmOutcome, "llm_calls"),
    Index("ix_llm_calls_job_created", "job_id", "created_at"),
    Index("ix_llm_calls_prompt", "prompt_id"),
)

llm_traces = Table(
    "llm_traces",
    metadata,
    Column(
        "llm_call_id",
        UUID(as_uuid=True),
        ForeignKey("llm_calls.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("request", JSONB, nullable=False),
    Column("response", JSONB, nullable=False),
)

tokens = Table(
    "tokens",
    metadata,
    uuid_pk(),
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("text", Text, nullable=False),
    Column("nlp_entity_type", Text, nullable=False),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("page_number", Integer, nullable=False),
    Column("sentence_number", Integer, nullable=False),
    Column("nlp_confidence", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("tier", Integer, nullable=False),
    Column("classification", Text),
    Column("confidence", Float),
    Column("reasoning", Text),
    Column("llm_call_id", UUID(as_uuid=True), ForeignKey("llm_calls.id", ondelete="SET NULL")),
    timestamp("classified_at", nullable=True),
    UniqueConstraint("run_id", "char_start", "char_end", name="uq_tokens_run_offsets"),
    CheckConstraint("char_end > char_start", name="ck_tokens_offsets"),
    one_of("nlp_confidence", enums.NlpConfidence, "tokens"),
    one_of("status", enums.TokenStatus, "tokens"),
    one_of("classification", enums.Category, "tokens"),
    Index("ix_tokens_run_classification", "run_id", "classification"),
    Index("ix_tokens_run_page", "run_id", "page_number"),
    Index("ix_tokens_pending", "run_id", "tier", postgresql_where=text("status = 'pending'")),
    Index("ix_tokens_classification", "classification"),
    Index("ix_tokens_llm_call", "llm_call_id"),
)

entity_ruler_patterns = Table(
    "entity_ruler_patterns",
    metadata,
    uuid_pk(),
    Column("ruleset_version", Integer, nullable=False),
    Column("label", Text, nullable=False),
    Column("pattern", JSONB, nullable=False),
    Column("confidence", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("created_by", Text, nullable=False),
    created_now(),
    one_of("confidence", enums.NlpConfidence, "entity_ruler_patterns"),
    one_of("status", enums.ConfigStatus, "entity_ruler_patterns"),
    Index("ix_entity_ruler_patterns_version", "ruleset_version"),
)

escalation_tiers = Table(
    "escalation_tiers",
    metadata,
    uuid_pk(),
    Column("ladder_version", Integer, nullable=False),
    Column("level", Integer, nullable=False),
    Column("model", Text),
    Column("prompt_id", UUID(as_uuid=True), ForeignKey("prompts.id")),
    Column("context_scope", Text, nullable=False),
    Column("accept_threshold", Float, nullable=False),
    Column("batch_size", Integer, nullable=False),
    Column("status", Text, nullable=False),
    UniqueConstraint("ladder_version", "level", name="uq_escalation_tiers_version_level"),
    one_of("context_scope", enums.ContextScope, "escalation_tiers"),
    one_of("status", enums.ConfigStatus, "escalation_tiers"),
)

golden_set = Table(
    "golden_set",
    metadata,
    uuid_pk(),
    Column("dataset", Text, nullable=False),
    Column("target_stage", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("expected", JSONB, nullable=False),
    Column("created_by", Text, nullable=False),
    created_now(),
    one_of("target_stage", enums.Stage, "golden_set"),
    Index("ix_golden_set_dataset_stage", "dataset", "target_stage"),
)
