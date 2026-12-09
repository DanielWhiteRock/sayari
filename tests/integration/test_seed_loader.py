"""Seeds are bootstrap-only: active on an empty database, drafts afterwards."""

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.seeds.loader import load_seeds

TABLES = ["prompts", "entity_ruler_patterns", "escalation_tiers", "golden_set"]


def counts(uow: SqlUnitOfWork) -> dict[str, int]:
    with uow.begin() as tx:
        return {
            name: tx.connection.execute(text(f"select count(*) from {name}")).scalar_one()
            for name in TABLES
        }


def copy_seeds(seeds_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "seeds"
    shutil.copytree(seeds_dir, target)
    return target


def edit_json(path: Path, **changes: object) -> None:
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


def test_first_seed_becomes_active(uow: SqlUnitOfWork, seeds_dir: Path) -> None:
    load_seeds(uow, seeds_dir)
    with uow.begin() as tx:
        assert tx.config.active_ruleset().version == 1
        assert tx.config.active_ladder().top_level == 3
        assert tx.config.active_prompt("classify_v1").version == 1
        assert tx.config.active_prompt("judge_v1").version == 1


def test_seeded_ladder_matches_the_design(uow: SqlUnitOfWork, seeds_dir: Path) -> None:
    load_seeds(uow, seeds_dir)
    with uow.begin() as tx:
        ladder = tx.config.active_ladder()
    scopes = [tier.context_scope.value for tier in ladder.tiers]
    assert scopes == ["none", "sentence", "paragraph", "section"]
    assert [tier.model for tier in ladder.tiers] == [
        None, "claude-haiku-5-5", "claude-haiku-5-5", "claude-opus-5-5",
    ]  # fmt: skip
    assert [tier.batch_size for tier in ladder.tiers[1:]] == [20, 10, 5]
    assert [tier.accept_threshold for tier in ladder.tiers[1:]] == [0.80, 0.80, 0.70]


def test_seeding_twice_changes_nothing(uow: SqlUnitOfWork, seeds_dir: Path) -> None:
    load_seeds(uow, seeds_dir)
    before = counts(uow)
    report = load_seeds(uow, seeds_dir)
    assert counts(uow) == before
    assert report.prompts_inserted == 0 and report.ruleset_inserted is False


def test_report_says_what_was_inserted(uow: SqlUnitOfWork, seeds_dir: Path) -> None:
    report = load_seeds(uow, seeds_dir)
    assert report.prompts_inserted == 2
    assert report.ruleset_inserted is True and report.ladder_inserted is True
    assert report.golden_cases >= 50


def test_higher_seed_version_arrives_as_draft_not_active(
    uow: SqlUnitOfWork, seeds_dir: Path, tmp_path: Path
) -> None:
    load_seeds(uow, seeds_dir)
    changed = copy_seeds(seeds_dir, tmp_path)
    edit_json(changed / "entity_ruler_patterns.json", version=2)
    load_seeds(uow, changed)
    with uow.begin() as tx:
        assert tx.config.active_ruleset().version == 1
        statuses = tx.connection.execute(
            text("select distinct status from entity_ruler_patterns where ruleset_version = 2")
        ).scalars()
        assert list(statuses) == ["draft"]


def test_higher_prompt_version_arrives_as_draft(
    uow: SqlUnitOfWork, seeds_dir: Path, tmp_path: Path
) -> None:
    load_seeds(uow, seeds_dir)
    changed = copy_seeds(seeds_dir, tmp_path)
    data = json.loads((changed / "prompts.json").read_text())
    data["prompts"][0]["version"] = 2
    (changed / "prompts.json").write_text(json.dumps(data))
    load_seeds(uow, changed)
    name = data["prompts"][0]["name"]
    with uow.begin() as tx:
        assert tx.config.active_prompt(name).version == 1


def test_invalid_seed_file_aborts_with_no_rows_written(
    uow: SqlUnitOfWork, seeds_dir: Path, tmp_path: Path
) -> None:
    broken = copy_seeds(seeds_dir, tmp_path)
    data = json.loads((broken / "escalation_tiers.json").read_text())
    data["tiers"][1]["accept_threshold"] = 7
    (broken / "escalation_tiers.json").write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        load_seeds(uow, broken)
    assert counts(uow) == dict.fromkeys(TABLES, 0)


def test_tier_naming_an_unknown_prompt_aborts(
    uow: SqlUnitOfWork, seeds_dir: Path, tmp_path: Path
) -> None:
    broken = copy_seeds(seeds_dir, tmp_path)
    data = json.loads((broken / "escalation_tiers.json").read_text())
    data["tiers"][1]["prompt"] = "missing_prompt"
    (broken / "escalation_tiers.json").write_text(json.dumps(data))
    with pytest.raises(LookupError):
        load_seeds(uow, broken)
    assert counts(uow) == dict.fromkeys(TABLES, 0)


def test_missing_seed_file_is_an_error(uow: SqlUnitOfWork, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_seeds(uow, tmp_path)
