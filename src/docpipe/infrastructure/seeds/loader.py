"""Load the JSON seed files. Bootstrap-only: active on an empty table, draft afterwards."""

import json
from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field

from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase, Ladder, NewTier, RulerPattern, Tier
from docpipe.domain.enums import ConfigStatus, ContextScope, PromptKind
from docpipe.infrastructure.db import config_writer as writer
from docpipe.infrastructure.db.uow import SqlTransaction, SqlUnitOfWork


class SeedPrompt(Frozen):
    name: str
    kind: PromptKind
    version: int = Field(ge=1)
    template: str


class SeedTier(Frozen):
    level: int
    model: str | None
    prompt: str | None
    context_scope: ContextScope
    accept_threshold: float = Field(ge=0.0, le=1.0)
    batch_size: int = Field(ge=1)


class SeedFiles(Frozen):
    prompts: list[SeedPrompt]
    ruleset_version: int = Field(ge=1)
    patterns: list[RulerPattern]
    ladder_version: int = Field(ge=1)
    tiers: list[SeedTier]
    golden: list[GoldenCase]


class SeedReport(BaseModel):
    prompts_inserted: int = 0
    ruleset_inserted: bool = False
    ladder_inserted: bool = False
    golden_cases: int = 0


def read_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


GOLDEN_FILES = ("golden_set.json", "golden_documents.json")


def read_golden(seeds_dir: Path) -> list[object]:
    """Hand-written cases, plus the cases built from whole documents when that file exists."""
    cases: list[object] = []
    for name in GOLDEN_FILES:
        path = seeds_dir / name
        if path.exists():
            cases.extend(cast(list[object], read_json(path)["cases"]))
    return cases


def read_seed_files(seeds_dir: Path) -> SeedFiles:
    """Read and validate every seed file before anything is written."""
    ruleset = read_json(seeds_dir / "entity_ruler_patterns.json")
    ladder = read_json(seeds_dir / "escalation_tiers.json")
    return SeedFiles.model_validate(
        {
            "prompts": read_json(seeds_dir / "prompts.json")["prompts"],
            "ruleset_version": ruleset["version"],
            "patterns": ruleset["patterns"],
            "ladder_version": ladder["version"],
            "tiers": ladder["tiers"],
            "golden": read_golden(seeds_dir),
        }
    )


def status_for(seed_version: int, current_max: int) -> ConfigStatus | None:
    """Active on an empty table, draft for a newer version, nothing otherwise."""
    if current_max == 0:
        return ConfigStatus.ACTIVE
    return ConfigStatus.DRAFT if seed_version > current_max else None


def seed_prompts(tx: SqlTransaction, prompts: list[SeedPrompt], created_by: str) -> int:
    inserted = 0
    for prompt in prompts:
        current = writer.max_prompt_version(tx.connection, prompt.name)
        status = status_for(prompt.version, current)
        if status is not None:
            writer.insert_prompt(
                tx.connection,
                prompt.name,
                prompt.kind,
                prompt.version,
                prompt.template,
                status,
                created_by,
            )
            inserted += 1
    return inserted


def seed_ruleset(tx: SqlTransaction, files: SeedFiles, created_by: str) -> bool:
    status = status_for(files.ruleset_version, writer.max_ruleset_version(tx.connection))
    if status is None:
        return False
    writer.insert_ruleset(tx.connection, files.ruleset_version, files.patterns, status, created_by)
    return True


def resolve_tier(tx: SqlTransaction, tier: SeedTier) -> NewTier:
    """Turn a seed tier's prompt name into the id of the newest version of that prompt."""
    prompt_id = None
    if tier.prompt is not None:
        version = writer.max_prompt_version(tx.connection, tier.prompt)
        if version == 0:
            raise LookupError(f"tier {tier.level} names unknown prompt {tier.prompt!r}")
        prompt_id = writer.prompt_id(tx.connection, tier.prompt, version)
    return NewTier(
        level=tier.level,
        model=tier.model,
        prompt_id=prompt_id,
        context_scope=tier.context_scope,
        accept_threshold=tier.accept_threshold,
        batch_size=tier.batch_size,
    )


def seed_ladder(tx: SqlTransaction, files: SeedFiles) -> bool:
    status = status_for(files.ladder_version, writer.max_ladder_version(tx.connection))
    if status is None:
        return False
    tiers = [resolve_tier(tx, tier) for tier in files.tiers]
    Ladder(version=files.ladder_version, tiers=[Tier(**tier.model_dump()) for tier in tiers])
    writer.insert_ladder(tx.connection, files.ladder_version, tiers, status)
    return True


def load_seeds(uow: SqlUnitOfWork, seeds_dir: Path, created_by: str = "seed") -> SeedReport:
    """Validate all seed files, then write them in one transaction."""
    files = read_seed_files(seeds_dir)
    with uow.begin() as tx:
        return SeedReport(
            prompts_inserted=seed_prompts(tx, files.prompts, created_by),
            ruleset_inserted=seed_ruleset(tx, files, created_by),
            ladder_inserted=seed_ladder(tx, files),
            golden_cases=tx.config.upsert_golden_cases(files.golden, created_by),
        )
