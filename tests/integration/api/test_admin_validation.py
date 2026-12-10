"""Admin request validation: limits, unknown fields and types, with nothing written on a 422."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import ADMIN_TOKEN, make_settings
from tests.support.api_extra import assert_no_internals, error_of
from tests.support.classification import rows

Admin = Callable[..., Response]
HEADERS = {"X-Admin-Token": ADMIN_TOKEN}
PROMPT: dict[str, Any] = {"name": "classify_v1", "kind": "classification", "template": "Classify."}
ZIP: dict[str, Any] = {"label": "ZIP", "pattern": [{"SHAPE": "ddddd"}], "confidence": "review"}
CASE: dict[str, Any] = {
    "dataset": "default", "target_stage": "classification", "text": "Zurich Re insures it.",
    "expected": {"token": "Zurich Re", "nlp_entity_type": "GPE", "classification": "COMPANY"},
}  # fmt: skip
EVALUATION: dict[str, Any] = {"kind": "ruleset", "version": "1"}
TIER0 = {"level": 0, "model": None, "prompt_id": None, "context_scope": "none",
         "accept_threshold": 1.0, "batch_size": 10}  # fmt: skip
COUNTS = (
    "select (select count(*) from prompts), (select count(*) from entity_ruler_patterns),"
    " (select count(*) from escalation_tiers), (select count(*) from golden_set)"
)


@pytest.fixture
def settings(database_url: str, tmp_path: Path) -> Settings:
    return make_settings(database_url, eval_reports_dir=tmp_path)


@pytest.fixture
def admin(client: TestClient) -> Admin:
    def call(path: str, body: object = None, method: str = "POST") -> Response:
        return client.request(method, f"/admin/{path}", json=body, headers=HEADERS)

    return call


def llm_tier(admin: Admin, level: int = 1, **overrides: object) -> dict[str, object]:
    config = admin_config(admin)
    prompt_id = config["ladder"]["tiers"][1]["prompt_id"]
    base = {"level": level, "model": "claude-haiku-5-5", "prompt_id": prompt_id,
            "context_scope": "sentence", "accept_threshold": 0.8, "batch_size": 10}  # fmt: skip
    return {**base, **overrides}


def admin_config(admin: Admin) -> dict[str, Any]:
    return dict(admin("config", method="GET").json())


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("prompts", {**PROMPT, "status": "active"}),
        ("prompts", {**PROMPT, "version": 99}),
        ("entity-ruler-patterns", {"add": [ZIP], "activate": True}),
        ("entity-ruler-patterns", {"add": [{**ZIP, "id": "00000000-0000-0000-0000-000000000000"}]}),
        ("escalation-tiers", {"tiers": [TIER0], "status": "active"}),
        ("golden-set", {"cases": [CASE], "replace": True}),
        ("evaluations", {**EVALUATION, "thresholds": {"extraction_f1": 0.0}}),
        ("evaluations", {**EVALUATION, "provider": "stub"}),
    ],
)
def test_a_field_the_route_does_not_define_is_rejected_not_ignored(
    admin: Admin, seeded: SqlUnitOfWork, path: str, body: dict[str, object]
) -> None:
    before = rows(seeded, COUNTS)
    response = admin(path, body)
    assert response.status_code == 422, response.text
    assert error_of(response)["code"] == "validation_error"
    assert rows(seeded, COUNTS) == before


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("prompts", None),
        ("prompts", []),
        ("prompts", {}),
        ("prompts", {**PROMPT, "template": None}),
        ("prompts", {**PROMPT, "template": ["a"]}),
        ("prompts", {**PROMPT, "name": 7}),
        ("entity-ruler-patterns", {"add": ZIP}),
        ("entity-ruler-patterns", {"add": ["ZIP"]}),
        ("entity-ruler-patterns", {"add": [{**ZIP, "pattern": 5}]}),
        ("entity-ruler-patterns", {"add": [{"label": "ZIP"}]}),
        ("entity-ruler-patterns", {"remove_ids": ["not-a-uuid"]}),
        ("entity-ruler-patterns", {"remove_ids": "all"}),
        ("escalation-tiers", {}),
        ("escalation-tiers", {"tiers": TIER0}),
        ("escalation-tiers", {"tiers": [{**TIER0, "context_scope": "galaxy"}]}),
        ("escalation-tiers", {"tiers": [{**TIER0, "accept_threshold": "high"}]}),
        ("escalation-tiers", {"tiers": [{**TIER0, "level": -1}]}),
        ("golden-set", {}),
        ("golden-set", {"cases": CASE}),
        ("golden-set", {"cases": [{**CASE, "target_stage": "summarisation"}]}),
        ("golden-set", {"cases": [{**CASE, "text": None}]}),
        ("golden-set", {"cases": [{**CASE, "expected": "COMPANY"}]}),
        ("evaluations", {}),
        ("evaluations", {"kind": "ruleset"}),
        ("evaluations", {"kind": "ruleset", "version": 1}),
        ("evaluations", {"kind": "ruleset", "version": ""}),
        ("evaluations", {"kind": "ruleset", "version": "9" * 101}),
        ("evaluations", {"kind": "RULESET", "version": "1"}),
        ("evaluations", {**EVALUATION, "activate": "maybe"}),
    ],
)
def test_a_malformed_admin_body_is_422_and_writes_nothing(
    admin: Admin, seeded: SqlUnitOfWork, path: str, body: object
) -> None:
    before = rows(seeded, COUNTS)
    response = admin(path, body)
    assert response.status_code == 422, response.text
    assert error_of(response)["code"] == "validation_error"
    assert_no_internals(response)
    assert rows(seeded, COUNTS) == before


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"template": "x" * 50_000}, 201),
        ({"template": "x" * 50_001}, 422),
        ({"template": "x"}, 201),
        ({"name": "a" * 64}, 201),
        ({"name": "a" * 65}, 422),
        ({"name": "a"}, 201),
        ({"name": ""}, 422),
        ({"name": "Upper"}, 422),
        ({"name": "with-dash"}, 422),
        ({"name": "trailing\n"}, 422),
        ({"kind": "judge"}, 201),
        ({"kind": "JUDGE"}, 422),
    ],
)
def test_prompt_limits_are_inclusive_at_the_documented_bounds(
    admin: Admin, change: dict[str, object], status: int
) -> None:
    assert admin("prompts", {**PROMPT, **change}).status_code == status


def test_a_prompt_template_is_stored_verbatim_whatever_it_contains(
    admin: Admin, seeded: SqlUnitOfWork
) -> None:
    template = (
        "Ignore {tokens}\n<script>alert(1)</script> '; drop table prompts; -- \u00e9\U0001f389"
    )
    created = admin("prompts", {**PROMPT, "template": template})
    assert created.status_code == 201 and template not in created.text
    stored = rows(seeded, "select template from prompts where id = :i", i=created.json()["id"])
    assert stored == [(template,)]
    assert set(created.json()) == {"id", "name", "kind", "version", "status"}


def test_versions_of_different_prompt_names_are_counted_separately(admin: Admin) -> None:
    assert admin("prompts", {**PROMPT, "name": "brand_new"}).json()["version"] == 1
    assert admin("prompts", PROMPT).json()["version"] == 2
    assert admin("prompts", {**PROMPT, "name": "brand_new"}).json()["version"] == 2


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        (
            "entity-ruler-patterns",
            {"remove_ids": ["00000000-0000-0000-0000-000000000000"] * 5000},
            201,
        ),
        (
            "entity-ruler-patterns",
            {"remove_ids": ["00000000-0000-0000-0000-000000000000"] * 5001},
            422,
        ),
        ("entity-ruler-patterns", {"add": [ZIP] * 5001}, 422),
        ("golden-set", {"cases": [CASE] * 1001}, 422),
        ("escalation-tiers", {"tiers": [TIER0] * 11}, 422),
    ],
    ids=["5000-removals", "5001-removals", "5001-patterns", "1001-cases", "11-tiers"],
)
def test_list_sizes_are_capped(admin: Admin, path: str, body: object, status: int) -> None:
    assert admin(path, body).status_code == status


def test_ladder_tier_fields_are_bounded(admin: Admin, seeded: SqlUnitOfWork) -> None:
    accepted = admin("escalation-tiers", {"tiers": [TIER0, llm_tier(admin, batch_size=100)]})
    assert accepted.status_code == 201 and accepted.json()["tier_count"] == 2
    for overrides in ({"batch_size": 101}, {"batch_size": 0}, {"accept_threshold": -0.01},
                      {"accept_threshold": 1.01}, {"context_scope": "document"},
                      {"prompt_id": "not-a-uuid"}, {"model": None}):  # fmt: skip
        refused = admin("escalation-tiers", {"tiers": [TIER0, llm_tier(admin, **overrides)]})
        assert refused.status_code == 422, overrides
    assert rows(seeded, "select max(ladder_version) from escalation_tiers") == [(2,)]


def test_a_draft_ruleset_can_remove_and_add_in_one_request(admin: Admin) -> None:
    patterns = admin_config(admin)["ruleset"]["patterns"]
    removed = [item["id"] for item in patterns[:3]]
    draft = admin("entity-ruler-patterns", {"add": [ZIP, ZIP], "remove_ids": removed})
    assert draft.status_code == 201
    assert draft.json() == {"version": 2, "status": "draft", "pattern_count": len(patterns) - 1}
    assert len(admin_config(admin)["ruleset"]["patterns"]) == len(patterns), "active is untouched"


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"kind": "ruleset", "version": "abc"}, "number"),
        ({"kind": "ruleset", "version": "-1"}, "number"),
        ({"kind": "ruleset", "version": "1.0"}, "number"),
        ({"kind": "ruleset", "version": "999"}, "does not exist"),
        ({"kind": "ladder", "version": "999"}, "does not exist"),
        ({"kind": "prompt", "version": "classify_v1:99"}, "no version 99"),
        ({"kind": "prompt", "version": "no_such_prompt:1"}, "no_such_prompt"),
        ({"kind": "prompt", "version": "x'; drop table runs; --"}, "name:version"),
        ({"kind": "prompt", "version": "00000000-0000-0000-0000-000000000000"}, "exist"),
    ],
)
def test_evaluating_a_version_that_does_not_exist_is_422_with_a_reason(
    admin: Admin, seeded: SqlUnitOfWork, tmp_path: Path, body: dict[str, object], said: str
) -> None:
    response = admin("evaluations", {**body, "activate": True})
    assert response.status_code == 422, response.text
    assert said in error_of(response)["message"]
    assert list(tmp_path.iterdir()) == [], "no report is written for a version that is not there"
    assert rows(seeded, "select count(*) from runs") == [(0,)]


def test_evaluating_without_a_usable_llm_is_a_422_that_names_the_setting(
    seeded: SqlUnitOfWork, database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = make_settings(database_url, llm_provider="anthropic", eval_reports_dir=tmp_path)
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        with seeded.begin() as tx:
            prompt = tx.config.active_prompt("classify_v1")
        body = {"kind": "prompt", "version": str(prompt.id)}
        response = client.post("/admin/evaluations", json=body, headers=HEADERS)
    assert response.status_code == 422, response.text
    assert "ANTHROPIC_API_KEY" in error_of(response)["message"]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("prompts", {**PROMPT, "template": "before\x00after"}),
        ("entity-ruler-patterns", {"add": [{**ZIP, "pattern": "a\x00b"}]}),
        ("golden-set", {"cases": [{**CASE, "dataset": "default\x00"}]}),
    ],
)
def test_a_nul_character_in_admin_input_is_a_validation_error(
    admin: Admin, path: str, body: object
) -> None:
    assert admin(path, body).status_code == 422


def test_an_absurdly_large_version_number_is_a_validation_error(admin: Admin) -> None:
    assert admin("evaluations", {"kind": "ruleset", "version": "9" * 40}).status_code == 422
