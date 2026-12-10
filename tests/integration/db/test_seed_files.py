"""The seed loader against hand-built seed directories: malformed files and partial updates."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, text

from docpipe.domain.enums import ConfigStatus, Stage
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.seeds.loader import load_seeds
from tests.support.db_extra import count_rows

CONFIG_TABLES = ["prompts", "entity_ruler_patterns", "escalation_tiers", "golden_set"]
Seeds = dict[str, Any]
Edit = Callable[[Seeds], None]


def minimal_seeds() -> Seeds:
    """The smallest complete set of seed files, keyed by file name."""
    return {
        "prompts.json": {
            "prompts": [
                {"name": "classify", "kind": "classification", "version": 1, "template": "C1"},
                {"name": "judge", "kind": "judge", "version": 1, "template": "J1"},
            ]
        },
        "entity_ruler_patterns.json": {
            "version": 1,
            "patterns": [
                {"label": "PRODUCT", "pattern": "Widget Pro", "confidence": "high"},
                {"label": "ORG", "pattern": [{"IS_TITLE": True}, {"LOWER": "gmbh"}],
                 "confidence": "review"},
            ],
        },
        "escalation_tiers.json": {
            "version": 1,
            "tiers": [
                {"level": 0, "model": None, "prompt": None, "context_scope": "none",
                 "accept_threshold": 1.0, "batch_size": 50},
                {"level": 1, "model": "small", "prompt": "classify", "context_scope": "sentence",
                 "accept_threshold": 0.8, "batch_size": 20},
            ],
        },
        "golden_set.json": {
            "cases": [
                {"dataset": "default", "target_stage": "extraction", "text": "Acme hired Ann.",
                 "expected": {"entities": []}},
                {"dataset": "default", "target_stage": "classification", "text": "Acme hired Ann.",
                 "expected": {"token": "Acme", "nlp_entity_type": "ORG",
                              "classification": "COMPANY"}},
            ]
        },
    }  # fmt: skip


def write(directory: Path, seeds: Seeds) -> Path:
    directory.mkdir(exist_ok=True)
    for name, content in seeds.items():
        body = content if isinstance(content, str) else json.dumps(content)
        (directory / name).write_text(body, encoding="utf-8")
    return directory


def edited(tmp_path: Path, edit: Edit, name: str = "edited") -> Path:
    seeds = minimal_seeds()
    edit(seeds)
    return write(tmp_path / name, seeds)


def snapshot(engine: Engine) -> dict[str, list[tuple[object, ...]]]:
    """Every configuration row, so two snapshots are equal only if nothing changed at all."""
    with engine.connect() as connection:
        return {
            table: [
                tuple(row) for row in connection.execute(text(f"select * from {table} order by id"))
            ]
            for table in CONFIG_TABLES
        }


def set_at(file: str, *path: object, value: object) -> Edit:
    def edit(seeds: Seeds) -> None:
        target = seeds[file]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


def drop(file: str, *path: object) -> Edit:
    def edit(seeds: Seeds) -> None:
        target = seeds[file]
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return edit


def raw(file: str, content: str) -> Edit:
    def edit(seeds: Seeds) -> None:
        seeds[file] = content

    return edit


PROMPTS, RULES, TIERS, GOLDEN = (
    "prompts.json",
    "entity_ruler_patterns.json",
    "escalation_tiers.json",
    "golden_set.json",
)
Invalid, BadJson = ValidationError, json.JSONDecodeError
MALFORMED: list[tuple[str, Edit, type[Exception]]] = [
    ("prompts file is not JSON", raw(PROMPTS, "{not json"), BadJson),
    ("tiers file is cut off", raw(TIERS, '{"version": 1, "tiers": ['), BadJson),
    ("golden file is empty", raw(GOLDEN, ""), BadJson),
    ("prompts key missing", drop(PROMPTS, "prompts"), KeyError),
    ("ruleset version missing", drop(RULES, "version"), KeyError),
    ("tiers key missing", drop(TIERS, "tiers"), KeyError),
    ("golden cases key missing", drop(GOLDEN, "cases"), KeyError),
    ("unknown prompt kind", set_at(PROMPTS, "prompts", 0, "kind", value="summary"), Invalid),
    ("prompt version zero", set_at(PROMPTS, "prompts", 1, "version", value=0), Invalid),
    ("prompt without template", drop(PROMPTS, "prompts", 0, "template"), Invalid),
    ("prompt with unknown field", set_at(PROMPTS, "prompts", 0, "notes", value="x"), Invalid),
    ("ruleset version not a number", set_at(RULES, "version", value="one"), Invalid),
    ("patterns not a list", set_at(RULES, "patterns", value={"label": "X"}), Invalid),
    ("empty pattern", set_at(RULES, "patterns", 0, "pattern", value=""), Invalid),
    ("empty label", set_at(RULES, "patterns", 1, "label", value=""), Invalid),
    ("unknown band", set_at(RULES, "patterns", 0, "confidence", value="medium"), Invalid),
    ("ladder version zero", set_at(TIERS, "version", value=0), Invalid),
    ("batch size zero", set_at(TIERS, "tiers", 1, "batch_size", value=0), Invalid),
    ("threshold above one", set_at(TIERS, "tiers", 1, "accept_threshold", value=1.5), Invalid),
    ("unknown context scope", set_at(TIERS, "tiers", 1, "context_scope", value="page"), Invalid),
    ("gap in tier levels", set_at(TIERS, "tiers", 1, "level", value=2), Invalid),
    ("duplicate tier level", set_at(TIERS, "tiers", 1, "level", value=0), Invalid),
    ("llm tier without model", set_at(TIERS, "tiers", 1, "model", value=None), Invalid),
    ("llm tier without prompt", set_at(TIERS, "tiers", 1, "prompt", value=None), Invalid),
    ("tier names unknown prompt", set_at(TIERS, "tiers", 1, "prompt", value="nobody"), LookupError),
    ("unknown golden stage", set_at(GOLDEN, "cases", 0, "target_stage", value="ocr"), Invalid),
    ("golden case without expected", drop(GOLDEN, "cases", 1, "expected"), Invalid),
    ("golden documents file is malformed", raw("golden_documents.json", "[1, 2"), BadJson),
]  # fmt: skip
malformed = pytest.mark.parametrize(
    "edit,error", [(edit, error) for _, edit, error in MALFORMED], ids=[m[0] for m in MALFORMED]
)


@malformed
def test_a_malformed_seed_directory_is_rejected_and_writes_nothing_to_an_empty_database(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path, edit: Edit, error: type[Exception]
) -> None:
    with pytest.raises(error):
        load_seeds(uow, edited(tmp_path, edit))
    assert {table: count_rows(clean_db, table) for table in CONFIG_TABLES} == dict.fromkeys(
        CONFIG_TABLES, 0
    )


@malformed
def test_a_malformed_newer_seed_directory_leaves_a_seeded_database_exactly_as_it_was(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path, edit: Edit, error: type[Exception]
) -> None:
    load_seeds(uow, write(tmp_path / "good", minimal_seeds()))
    before = snapshot(clean_db)

    def newer_and_broken(seeds: Seeds) -> None:
        seeds[PROMPTS]["prompts"][0]["version"] = 2
        seeds[RULES]["version"] = 2
        seeds[TIERS]["version"] = 2
        seeds[GOLDEN]["cases"][0]["expected"] = {"entities": ["changed"]}
        edit(seeds)

    with pytest.raises(error):
        load_seeds(uow, edited(tmp_path, newer_and_broken))
    assert snapshot(clean_db) == before


def test_a_minimal_seed_directory_becomes_the_active_configuration(
    uow: SqlUnitOfWork, tmp_path: Path
) -> None:
    report = load_seeds(uow, write(tmp_path, minimal_seeds()))
    assert report.model_dump() == {
        "prompts_inserted": 2,
        "ruleset_inserted": True,
        "ladder_inserted": True,
        "golden_cases": 2,
    }
    with uow.begin() as tx:
        classify = tx.config.active_prompt("classify")
        ruleset, ladder = tx.config.active_ruleset(), tx.config.active_ladder()
        assert tx.config.active_prompt("judge").template == "J1"
        assert len(tx.config.golden_cases("default", Stage.EXTRACTION)) == 1
        assert len(tx.config.golden_cases("default", Stage.CLASSIFICATION)) == 1
    stored = {item.label: item.pattern for item in ruleset.patterns}
    assert stored == {"PRODUCT": "Widget Pro", "ORG": [{"IS_TITLE": True}, {"LOWER": "gmbh"}]}
    assert [tier.prompt_id for tier in ladder.tiers] == [None, classify.id]
    assert [tier.model for tier in ladder.tiers] == [None, "small"]


def test_loading_the_same_directory_again_reports_nothing_new_and_touches_no_row(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path
) -> None:
    directory = write(tmp_path, minimal_seeds())
    load_seeds(uow, directory)
    before = snapshot(clean_db)
    report = load_seeds(uow, directory)
    assert (report.prompts_inserted, report.ruleset_inserted, report.ladder_inserted) == (
        0,
        False,
        False,
    )
    assert report.golden_cases == 2, "golden cases are upserted every time"
    assert snapshot(clean_db) == before


def test_the_seed_version_numbers_are_kept_when_bootstrapping(
    uow: SqlUnitOfWork, tmp_path: Path
) -> None:
    def renumber(seeds: Seeds) -> None:
        seeds[RULES]["version"] = 7
        seeds[TIERS]["version"] = 4
        seeds[PROMPTS]["prompts"][0]["version"] = 3

    load_seeds(uow, edited(tmp_path, renumber))
    with uow.begin() as tx:
        assert tx.config.active_ruleset().version == 7
        assert tx.config.active_ladder().version == 4
        assert tx.config.active_prompt("classify").version == 3


def test_who_ran_the_seed_is_recorded_on_every_row_that_has_an_author(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path
) -> None:
    load_seeds(uow, write(tmp_path, minimal_seeds()), created_by="bootstrap")
    for table in ("prompts", "entity_ruler_patterns", "golden_set"):
        assert count_rows(clean_db, table, "created_by <> 'bootstrap'") == 0, table
        assert count_rows(clean_db, table) == 2, table


def test_a_stored_version_is_never_overwritten_by_a_seed_file_with_the_same_number(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path
) -> None:
    load_seeds(uow, write(tmp_path / "first", minimal_seeds()))
    before = snapshot(clean_db)

    def rewrite_in_place(seeds: Seeds) -> None:
        seeds[PROMPTS]["prompts"][0]["template"] = "Quietly different."
        seeds[RULES]["patterns"][0]["pattern"] = "Something Else"
        seeds[TIERS]["tiers"][1]["model"] = "bigger"

    report = load_seeds(uow, edited(tmp_path, rewrite_in_place))
    assert report.prompts_inserted == 0
    assert snapshot(clean_db) == before


def test_a_newer_ladder_arrives_as_a_draft_pointing_at_the_newest_prompt_version(
    uow: SqlUnitOfWork, tmp_path: Path
) -> None:
    load_seeds(uow, write(tmp_path / "first", minimal_seeds()))

    def newer(seeds: Seeds) -> None:
        seeds[PROMPTS]["prompts"][0].update(version=2, template="C2")
        seeds[TIERS]["version"] = 2
        seeds[TIERS]["tiers"][1]["batch_size"] = 5

    report = load_seeds(uow, edited(tmp_path, newer))
    assert (report.prompts_inserted, report.ruleset_inserted, report.ladder_inserted) == (
        1,
        False,
        True,
    )
    with uow.begin() as tx:
        assert tx.config.active_ladder().version == 1
        assert tx.config.ladder_status(2) is ConfigStatus.DRAFT
        draft_prompt = tx.config.prompt_by_version("classify", 2)
        assert draft_prompt.status is ConfigStatus.DRAFT
        assert tx.config.ladder(2).tiers[1].prompt_id == draft_prompt.id
        assert tx.config.ladder(2).tiers[1].batch_size == 5
        assert (
            tx.config.active_ladder().tiers[1].prompt_id == tx.config.active_prompt("classify").id
        )


def test_loading_newer_seeds_twice_stores_each_draft_once(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path
) -> None:
    load_seeds(uow, write(tmp_path / "first", minimal_seeds()))

    def newer(seeds: Seeds) -> None:
        seeds[PROMPTS]["prompts"][1]["version"] = 2
        seeds[RULES]["version"] = 2
        seeds[TIERS]["version"] = 2

    directory = edited(tmp_path, newer)
    load_seeds(uow, directory)
    before = snapshot(clean_db)
    report = load_seeds(uow, directory)
    assert (report.prompts_inserted, report.ruleset_inserted, report.ladder_inserted) == (
        0,
        False,
        False,
    )
    assert snapshot(clean_db) == before
    assert count_rows(clean_db, "prompts", "status = 'draft'") == 1


def test_a_prompt_name_seen_for_the_first_time_is_active_straight_away(
    uow: SqlUnitOfWork, tmp_path: Path
) -> None:
    load_seeds(uow, write(tmp_path / "first", minimal_seeds()))

    def add_prompt(seeds: Seeds) -> None:
        seeds[PROMPTS]["prompts"].append(
            {"name": "triage", "kind": "classification", "version": 1, "template": "T1"}
        )

    report = load_seeds(uow, edited(tmp_path, add_prompt))
    assert report.prompts_inserted == 1
    with uow.begin() as tx:
        assert tx.config.active_prompt("triage").template == "T1"
        assert tx.config.active_prompt("classify").template == "C1"


def test_two_versions_of_one_prompt_in_the_file_give_one_active_and_one_draft(
    uow: SqlUnitOfWork, tmp_path: Path
) -> None:
    def add_second_version(seeds: Seeds) -> None:
        seeds[PROMPTS]["prompts"].append(
            {"name": "judge", "kind": "judge", "version": 2, "template": "J2"}
        )

    report = load_seeds(uow, edited(tmp_path, add_second_version))
    assert report.prompts_inserted == 3
    with uow.begin() as tx:
        assert tx.config.active_prompt("judge").template == "J1"
        assert tx.config.prompt_by_version("judge", 2).status is ConfigStatus.DRAFT


def test_whole_document_golden_cases_are_loaded_when_that_file_is_present(
    uow: SqlUnitOfWork, tmp_path: Path
) -> None:
    def add_documents(seeds: Seeds) -> None:
        seeds["golden_documents.json"] = {
            "cases": [
                {"dataset": "documents", "target_stage": "extraction", "text": "A long document.",
                 "expected": {"entities": []}},
            ]
        }  # fmt: skip

    report = load_seeds(uow, edited(tmp_path, add_documents))
    assert report.golden_cases == 3
    with uow.begin() as tx:
        (document_case,) = tx.config.golden_cases("documents", Stage.EXTRACTION)
        assert document_case.text == "A long document."
        assert len(tx.config.golden_cases("default", Stage.EXTRACTION)) == 1


def test_edited_golden_cases_are_updated_in_place_and_removed_ones_stay(
    uow: SqlUnitOfWork, clean_db: Engine, tmp_path: Path
) -> None:
    load_seeds(uow, write(tmp_path / "first", minimal_seeds()))

    def change_golden(seeds: Seeds) -> None:
        kept = seeds[GOLDEN]["cases"][0]
        kept["expected"] = {"entities": [{"text": "Acme", "type": "ORG"}]}
        added = {"dataset": "default", "target_stage": "extraction", "text": "Bob left.",
                 "expected": {"entities": []}}  # fmt: skip
        seeds[GOLDEN]["cases"] = [kept, added]

    report = load_seeds(uow, edited(tmp_path, change_golden))
    assert report.golden_cases == 2
    with uow.begin() as tx:
        extraction = {
            case.text: case.expected for case in tx.config.golden_cases("default", Stage.EXTRACTION)
        }
        assert extraction == {
            "Acme hired Ann.": {"entities": [{"text": "Acme", "type": "ORG"}]},
            "Bob left.": {"entities": []},
        }
        assert len(tx.config.golden_cases("default", Stage.CLASSIFICATION)) == 1
    assert count_rows(clean_db, "golden_set") == 3
