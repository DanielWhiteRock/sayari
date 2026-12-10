"""The admin workflow end to end: draft, evaluate, activate, and what a document then sees."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import ADMIN_TOKEN, Process, make_settings
from tests.support.api_extra import error_of, get_json, submit
from tests.support.classification import rows

Admin = Callable[..., Response]
REF = {"label": "REF", "pattern": [{"TEXT": {"REGEX": "^QX[0-9]{4}ZZ$"}}], "confidence": "high"}
NOISE = {"label": "NOISE", "pattern": [{"IS_ALPHA": True}], "confidence": "high"}
SHIPPING = "Send the parcel to Maria Lopez, reference QX7741ZZ, before Friday."
RULESET = "select distinct ruleset_version, status from entity_ruler_patterns order by 1"


@pytest.fixture
def settings(database_url: str, tmp_path: Path) -> Settings:
    return make_settings(database_url, eval_reports_dir=tmp_path)


@pytest.fixture
def admin(client: TestClient) -> Admin:
    def call(path: str, body: object = None, method: str = "POST") -> Response:
        headers = {"X-Admin-Token": ADMIN_TOKEN}
        return client.request(method, f"/admin/{path}", json=body, headers=headers)

    return call


def active(admin: Admin) -> dict[str, Any]:
    return dict(admin("config", method="GET").json())


def entity_types(client: TestClient, document_id: str) -> dict[str, str]:
    items = get_json(client, f"/documents/{document_id}/tokens", limit=500)["items"]
    return {item["text"]: item["nlp_entity_type"] for item in items}


def test_an_activated_pattern_applies_to_new_runs_and_not_to_finished_ones(
    admin: Admin, client: TestClient, process: Process, seeded: SqlUnitOfWork
) -> None:
    process("before", SHIPPING)
    assert entity_types(client, "before").get("QX7741ZZ") != "REF"

    assert admin("entity-ruler-patterns", {"add": [REF]}).json()["version"] == 2
    process("while-draft", SHIPPING)
    assert entity_types(client, "while-draft").get("QX7741ZZ") != "REF", "a draft changes nothing"

    report = admin("evaluations", {"kind": "ruleset", "version": "2", "activate": True}).json()
    assert report["passed"] is True and report["activated"] is True
    assert active(admin)["ruleset"]["version"] == 2
    assert rows(seeded, RULESET) == [(1, "retired"), (2, "active")]

    process("after", SHIPPING)
    assert entity_types(client, "after")["QX7741ZZ"] == "REF"
    assert entity_types(client, "before").get("QX7741ZZ") != "REF", (
        "finished runs are not rewritten"
    )
    pinned = rows(seeded, "select document_id, ruleset_version from runs order by created_at")
    assert pinned == [("before", 1), ("while-draft", 1), ("after", 2)]

    process("before", SHIPPING + " ")
    assert entity_types(client, "before")["QX7741ZZ"] == "REF", (
        "a rerun picks up the active ruleset"
    )


def test_evaluating_without_activate_only_reports(
    admin: Admin, seeded: SqlUnitOfWork, tmp_path: Path
) -> None:
    admin("entity-ruler-patterns", {"add": [REF]})
    for body in ({"kind": "ruleset", "version": "2"},
                 {"kind": "ruleset", "version": "2", "activate": False}):  # fmt: skip
        report = admin("evaluations", body).json()
        assert report["passed"] is True and report["activated"] is False
    assert rows(seeded, RULESET) == [(1, "active"), (2, "draft")]
    assert len(list(tmp_path.glob("*-ruleset-2.json"))) >= 1


def test_a_draft_that_fails_the_gate_is_not_activated_and_says_why(
    admin: Admin, client: TestClient, process: Process, seeded: SqlUnitOfWork
) -> None:
    assert admin("entity-ruler-patterns", {"add": [NOISE]}).status_code == 201
    response = admin("evaluations", {"kind": "ruleset", "version": "2", "activate": True})
    assert response.status_code == 200, "a failed gate is a result, not an error"
    report = response.json()
    assert report["passed"] is False and report["activated"] is False
    assert any(reason.startswith("extraction_f1") for reason in report["reasons"])
    assert rows(seeded, RULESET) == [(1, "active"), (2, "draft")]
    assert active(admin)["ruleset"]["version"] == 1
    process("doc-1", SHIPPING)
    assert "NOISE" not in entity_types(client, "doc-1").values()


def test_a_ruleset_cannot_be_emptied(admin: Admin, seeded: SqlUnitOfWork) -> None:
    patterns = active(admin)["ruleset"]["patterns"]
    response = admin("entity-ruler-patterns", {"remove_ids": [item["id"] for item in patterns]})
    assert response.status_code == 422 and "at least one pattern" in error_of(response)["message"]
    assert rows(seeded, RULESET) == [(1, "active")]


def test_an_evaluation_report_carries_scores_and_no_text_of_processed_documents(
    admin: Admin, process: Process
) -> None:
    process("doc-1", SHIPPING)
    report = admin("evaluations", {"kind": "ruleset", "version": "1"})
    assert report.status_code == 200
    body = report.json()
    assert {"passed", "activated", "reasons", "scores", "golden_size", "kind", "version"} <= set(
        body
    )
    assert all({"name", "value", "threshold", "passed"} <= set(score) for score in body["scores"])
    assert "QX7741ZZ" not in report.text and SHIPPING not in report.text


def test_a_stub_provider_never_activates_a_prompt(admin: Admin, seeded: SqlUnitOfWork) -> None:
    prompt = {"name": "classify_v1", "kind": "classification", "template": "Classify better."}
    draft = admin("prompts", prompt).json()
    for version in (draft["id"], "classify_v1:2"):
        response = admin("evaluations", {"kind": "prompt", "version": version, "activate": True})
        assert response.status_code == 200, response.text
        assert response.json()["activated"] is False
    statuses = rows(seeded, "select version, status from prompts where name = 'classify_v1'"
                            " order by version")  # fmt: skip
    assert statuses == [(1, "active"), (2, "draft")]


def test_a_ladder_draft_the_stub_cannot_pass_stays_a_draft_and_new_runs_keep_the_old_ladder(
    admin: Admin, client: TestClient, seeded: SqlUnitOfWork
) -> None:
    keys = ("level", "model", "prompt_id", "context_scope", "accept_threshold", "batch_size")
    shorter = [{key: tier[key] for key in keys} for tier in active(admin)["ladder"]["tiers"][:2]]
    draft = admin("escalation-tiers", {"tiers": shorter})
    assert draft.status_code == 201 and draft.json()["tier_count"] == 2
    evaluated = admin("evaluations", {"kind": "ladder", "version": "2", "activate": True})
    assert evaluated.status_code == 200
    report = evaluated.json()
    assert report["activated"] is False
    assert any(reason.startswith("classification_accuracy") for reason in report["reasons"])
    assert [tier["level"] for tier in active(admin)["ladder"]["tiers"]] == [0, 1, 2, 3]
    submit(client, "doc-1", SHIPPING)
    assert rows(seeded, "select ladder_version from runs") == [(1,)]
    assert rows(seeded, "select count(*) from llm_calls") == [(0,)], "evaluation is not production"


def test_golden_cases_are_validated_against_their_own_text(admin: Admin) -> None:
    expected = {"token": "Maria Lopez", "nlp_entity_type": "PERSON", "classification": "PERSON"}
    case: dict[str, object] = {
        "dataset": "default", "target_stage": "classification", "text": SHIPPING,
        "expected": expected,
    }  # fmt: skip
    assert admin("golden-set", {"cases": [case]}).json() == {"upserted": 1}
    absent = {**case, "expected": {**expected, "token": "Peter Novak"}}
    mixed = admin("golden-set", {"cases": [case, absent]})
    assert mixed.status_code == 422 and error_of(mixed)["code"] == "validation_error"
    assert SHIPPING not in mixed.text
