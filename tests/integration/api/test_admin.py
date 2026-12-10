"""Admin API: drafts of prompts, entity ruler patterns, the ladder, and golden cases."""

from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.integration.api.conftest import ADMIN_TOKEN, EXAMPLE, make_settings
from tests.support.classification import rows

Admin = Callable[..., Response]
PROMPT = {"name": "classify_v1", "kind": "classification", "template": "Classify carefully."}
ZIP_PATTERN = {"label": "ZIP", "pattern": [{"SHAPE": "ddddd"}], "confidence": "review"}


@pytest.fixture
def admin(client: TestClient) -> Admin:
    def call(path: str, body: object = None, method: str = "POST") -> Response:
        headers = {"X-Admin-Token": ADMIN_TOKEN}
        return client.request(method, f"/admin/{path}", json=body, headers=headers)

    return call


def config(admin: Admin) -> dict[str, Any]:
    response = admin("config", method="GET")
    assert response.status_code == 200, response.text
    return dict(response.json())


def tier(level: int, prompt_id: str | None, **overrides: object) -> dict[str, object]:
    base = {
        "level": level, "model": "claude-haiku-5-5" if level else None, "prompt_id": prompt_id,
        "context_scope": "sentence" if level else "none", "accept_threshold": 0.8,
        "batch_size": 10,
    }  # fmt: skip
    return {**base, **overrides}


def test_admin_requires_token(client: TestClient) -> None:
    for headers in ({}, {"X-Admin-Token": "wrong"}, {"X-Admin-Token": ""}):
        response = client.post("/admin/prompts", json=PROMPT, headers=headers)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "unauthorized"
    assert client.get("/admin/config").status_code == 401


def test_admin_is_unavailable_when_no_token_is_configured(
    seeded: SqlUnitOfWork, database_url: str
) -> None:
    def clients() -> Iterator[TestClient]:
        for token in (None, ""):
            app = create_app(make_settings(database_url, admin_api_token=token))
            with TestClient(app) as test_client:
                yield test_client

    for test_client in clients():
        for sent in ({}, {"X-Admin-Token": ""}, {"X-Admin-Token": "anything"}):
            response = test_client.post("/admin/prompts", json=PROMPT, headers=sent)
            assert response.status_code == 503


def test_prompt_draft_gets_next_version_and_is_not_active(
    admin: Admin, seeded: SqlUnitOfWork
) -> None:
    response = admin("prompts", PROMPT)
    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["name"], body["version"], body["status"]) == ("classify_v1", 2, "draft")
    assert admin("prompts", PROMPT).json()["version"] == 3
    statuses = rows(
        seeded, "select version, status from prompts where name = 'classify_v1' order by version"
    )
    assert statuses == [(1, "active"), (2, "draft"), (3, "draft")]


@pytest.mark.parametrize(
    "change",
    [{"template": ""}, {"template": "x" * 50_001}, {"kind": "poem"}, {"name": "bad name!"}],
)
def test_invalid_prompt_is_422(admin: Admin, change: dict[str, object]) -> None:
    assert admin("prompts", {**PROMPT, **change}).status_code == 422


def test_config_shows_active_versions_with_pattern_ids(admin: Admin) -> None:
    body = config(admin)
    assert body["ruleset"]["version"] == 1 and len(body["ruleset"]["patterns"]) == 13
    assert all(item["id"] for item in body["ruleset"]["patterns"])
    assert [item["level"] for item in body["ladder"]["tiers"]] == [0, 1, 2, 3]
    assert body["ladder"]["tiers"][1]["prompt_name"] == "classify_v1"
    assert (
        body["ladder"]["tiers"][1]["prompt_id"] and body["ladder"]["tiers"][0]["prompt_id"] is None
    )


def test_ruleset_draft_copies_active_and_applies_changes(
    admin: Admin, seeded: SqlUnitOfWork
) -> None:
    removed = config(admin)["ruleset"]["patterns"][0]["id"]
    response = admin("entity-ruler-patterns", {"add": [ZIP_PATTERN], "remove_ids": [removed]})
    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["version"], body["status"], body["pattern_count"]) == (2, "draft", 13)
    counted = rows(
        seeded,
        "select ruleset_version, status, count(*) from entity_ruler_patterns"
        " group by 1, 2 order by 1",
    )
    assert counted == [(1, "active", 13), (2, "draft", 13)]
    labels = rows(seeded, "select label from entity_ruler_patterns where ruleset_version = 2")
    assert ("ZIP",) in labels
    assert config(admin)["ruleset"]["version"] == 1


@pytest.mark.parametrize(
    "pattern",
    [
        [{"NOT_A_REAL_ATTRIBUTE": "x"}],
        [{"TEXT": {"REGEX": "(unclosed"}}],
        [{"LOWER": {"IN": "not-a-list"}}],
        [],
        "",
    ],
)
def test_invalid_spacy_pattern_is_422_and_writes_nothing(
    admin: Admin, seeded: SqlUnitOfWork, pattern: object
) -> None:
    bad = {**ZIP_PATTERN, "pattern": pattern}
    response = admin("entity-ruler-patterns", {"add": [ZIP_PATTERN, bad]})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "validation_error"
    assert rows(seeded, "select distinct ruleset_version from entity_ruler_patterns") == [(1,)]


def test_overlong_regex_is_rejected(admin: Admin, seeded: SqlUnitOfWork) -> None:
    ok = {**ZIP_PATTERN, "pattern": [{"TEXT": {"REGEX": "a" * 200}}]}
    nested = {**ZIP_PATTERN, "pattern": [{"TEXT": {"NOT_IN": ["x"], "REGEX": "a" * 201}}]}
    assert admin("entity-ruler-patterns", {"add": [nested]}).status_code == 422
    assert admin("entity-ruler-patterns", {"add": [ok]}).status_code == 201


def test_too_many_patterns_are_rejected(admin: Admin) -> None:
    response = admin("entity-ruler-patterns", {"add": [ZIP_PATTERN] * 1988})
    assert response.status_code == 422 and "2000" in response.json()["error"]["message"]


@pytest.mark.parametrize("label", ["lower", "HAS SPACE", "", "X" * 33])
def test_bad_label_or_band_is_422(admin: Admin, label: str) -> None:
    assert (
        admin("entity-ruler-patterns", {"add": [{**ZIP_PATTERN, "label": label}]}).status_code
        == 422
    )
    medium = {**ZIP_PATTERN, "confidence": "medium"}
    assert admin("entity-ruler-patterns", {"add": [medium]}).status_code == 422


def test_ladder_draft_is_created_from_tiers(admin: Admin, seeded: SqlUnitOfWork) -> None:
    prompt_id = admin("prompts", PROMPT).json()["id"]
    response = admin("escalation-tiers", {"tiers": [tier(0, None), tier(1, prompt_id)]})
    assert response.status_code == 201, response.text
    assert (response.json()["version"], response.json()["status"]) == (2, "draft")
    stored = rows(
        seeded,
        "select level, status, prompt_id::text from escalation_tiers"
        " where ladder_version = 2 order by level",
    )
    assert stored == [(0, "draft", None), (1, "draft", prompt_id)]


def test_ladder_draft_with_gap_in_levels_is_422(admin: Admin, seeded: SqlUnitOfWork) -> None:
    prompt_id = config(admin)["ladder"]["tiers"][1]["prompt_id"]
    bodies = [
        [tier(0, None), tier(2, prompt_id)],
        [tier(1, prompt_id)],
        [tier(0, None), tier(1, None)],
        [tier(0, None), tier(1, prompt_id, model=None)],
        [tier(0, None), tier(1, "00000000-0000-0000-0000-000000000000")],
        [tier(0, None), tier(1, prompt_id, accept_threshold=1.5)],
        [tier(0, None), tier(1, prompt_id, batch_size=0)],
        [tier(0, None), tier(1, prompt_id, batch_size=101)],
        [tier(0, None), tier(1, prompt_id), tier(1, prompt_id)],
        [],
    ]
    for tiers in bodies:
        response = admin("escalation-tiers", {"tiers": tiers})
        assert response.status_code == 422, (tiers, response.text)
    assert rows(seeded, "select distinct ladder_version from escalation_tiers") == [(1,)]


def test_ladder_tier_cannot_use_a_judge_prompt(admin: Admin) -> None:
    judge = admin("prompts", {**PROMPT, "name": "judge_v1", "kind": "judge"}).json()["id"]
    response = admin("escalation-tiers", {"tiers": [tier(0, None), tier(1, judge)]})
    assert response.status_code == 422 and "classification" in response.json()["error"]["message"]


def test_drafts_do_not_affect_a_new_run(
    admin: Admin, client: TestClient, seeded: SqlUnitOfWork
) -> None:
    prompt_id = admin("prompts", PROMPT).json()["id"]
    assert admin("entity-ruler-patterns", {"add": [ZIP_PATTERN]}).status_code == 201
    assert (
        admin("escalation-tiers", {"tiers": [tier(0, None), tier(1, prompt_id)]}).status_code == 201
    )
    assert client.post("/process", json={"document_id": "d", "text": EXAMPLE}).status_code == 202
    assert rows(seeded, "select ruleset_version, ladder_version from runs") == [(1, 1)]


def test_golden_set_upsert(admin: Admin, seeded: SqlUnitOfWork) -> None:
    before = cast(int, rows(seeded, "select count(*) from golden_set")[0][0])
    case = {
        "dataset": "default", "target_stage": "classification",
        "text": "Zurich Re insures the vessel.",
        "expected": {"token": "Zurich Re", "nlp_entity_type": "GPE", "classification": "COMPANY"},
    }  # fmt: skip
    assert admin("golden-set", {"cases": [case]}).json() == {"upserted": 1}
    assert admin("golden-set", {"cases": [case]}).json() == {"upserted": 1}
    assert rows(seeded, "select count(*) from golden_set")[0][0] == before + 1
    entity = {"text": "Zurich Re", "type": "ORG", "char_start": 0, "char_end": 9}
    extraction = {**case, "target_stage": "extraction", "expected": {"entities": [entity]}}
    assert admin("golden-set", {"cases": [extraction]}).status_code == 200
    assert rows(seeded, "select count(*) from golden_set")[0][0] == before + 2


@pytest.mark.parametrize(
    "expected",
    [
        {"token": "Zurich Re", "nlp_entity_type": "GPE", "classification": "ROBOT"},
        {"token": "Not in the text", "nlp_entity_type": "GPE", "classification": "COMPANY"},
        {"token": "Zurich Re"},
        {"entities": []},
    ],
)
def test_malformed_golden_case_is_422(admin: Admin, expected: dict[str, object]) -> None:
    case = {
        "dataset": "default", "target_stage": "classification",
        "text": "Zurich Re insures the vessel.", "expected": expected,
    }  # fmt: skip
    assert admin("golden-set", {"cases": [case]}).status_code == 422


def test_golden_extraction_case_with_wrong_offsets_is_422(admin: Admin) -> None:
    entity = {"text": "Zurich Re", "type": "ORG", "char_start": 3, "char_end": 12}
    case = {
        "dataset": "default", "target_stage": "extraction",
        "text": "Zurich Re insures the vessel.", "expected": {"entities": [entity]},
    }  # fmt: skip
    assert admin("golden-set", {"cases": [case]}).status_code == 422
