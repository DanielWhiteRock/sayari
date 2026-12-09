"""The evaluate command and the admin evaluations endpoint."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docpipe.domain.config_models import RulerPattern, RulesetChanges
from docpipe.domain.enums import NlpConfidence
from docpipe.entrypoints import evaluate
from docpipe.entrypoints.api.app import create_app
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from tests.integration.api.conftest import ADMIN_TOKEN, make_settings
from tests.support.classification import rows

ZIP = RulerPattern(label="ZIP", pattern=[{"SHAPE": "ddddd"}], confidence=NlpConfidence.REVIEW)
HEADERS = {"X-Admin-Token": ADMIN_TOKEN}


@pytest.fixture
def env(database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.setenv("EVAL_REPORTS_DIR", str(tmp_path))
    return tmp_path


def draft(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        tx.config.create_ruleset_draft(RulesetChanges(add=[ZIP]), "test")


def test_command_scores_the_active_ruleset_and_exits_zero(
    seeded: SqlUnitOfWork, env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert evaluate.main(["--kind", "ruleset", "--version", "1"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] is True and printed["activated"] is False
    assert Path(printed["report"]).exists() and printed["scores"]["extraction_f1"] >= 0.8


def test_command_activates_a_passing_draft(seeded: SqlUnitOfWork, env: Path) -> None:
    draft(seeded)
    assert evaluate.main(["--kind", "ruleset", "--version", "2", "--activate"]) == 0
    assert rows(seeded, "select distinct status from entity_ruler_patterns"
                " where ruleset_version = 2") == [("active",)]  # fmt: skip


def test_command_exits_one_when_the_gate_fails_and_two_on_a_bad_version(
    seeded: SqlUnitOfWork, env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with seeded.begin() as tx:
        prompt = tx.config.active_prompt("classify_v1")
    assert evaluate.main(["--kind", "prompt", "--version", str(prompt.id)]) == 1
    assert evaluate.main(["--kind", "ruleset", "--version", "42"]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_command_can_save_the_baseline(seeded: SqlUnitOfWork, env: Path) -> None:
    assert evaluate.main(["--kind", "ruleset", "--version", "1", "--save-baseline"]) == 0
    assert json.loads((env / "baseline.json").read_text())["golden_size"] == 56


def test_admin_evaluations_endpoint_returns_the_report(
    seeded: SqlUnitOfWork, database_url: str, tmp_path: Path
) -> None:
    draft(seeded)
    app = create_app(make_settings(database_url, eval_reports_dir=tmp_path))
    with TestClient(app) as client:
        body = {"kind": "ruleset", "version": "2", "activate": True}
        assert client.post("/admin/evaluations", json=body).status_code == 401
        response = client.post("/admin/evaluations", json=body, headers=HEADERS)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["passed"] and report["activated"] and report["kind"] == "ruleset"
        assert report["scores"][0]["name"] == "extraction_f1"
        assert len(list(tmp_path.glob("*-ruleset-2.json"))) == 1
        missing = client.post(
            "/admin/evaluations", json={"kind": "ruleset", "version": "9"}, headers=HEADERS
        )
        assert missing.status_code == 422
        bad_kind = client.post(
            "/admin/evaluations", json={"kind": "everything", "version": "1"}, headers=HEADERS
        )
        assert bad_kind.status_code == 422
