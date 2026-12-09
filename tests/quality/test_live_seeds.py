"""The live configuration in /seeds, measured against the live golden set.

These are the only tests that change meaning when the seeds change: they are the
proof that what ships meets the bar, with no LLM needed.
"""

import json
from pathlib import Path

import pytest
from sqlalchemy import Engine, text

from docpipe.application.context import OffsetContextBuilder
from docpipe.application.evaluation.evaluate import EvaluateAndActivate
from docpipe.application.evaluation.judge import StubJudge
from docpipe.domain.entities import DocumentPart
from docpipe.domain.evaluation import EvalReport
from docpipe.domain.golden import validate_golden_case
from docpipe.infrastructure.db.tables import metadata
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.eval.files import FileReportStore, load_thresholds
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.seeds.loader import load_seeds, read_seed_files
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES
from tests.support.fakes import FakeClock

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ROOT / "seeds"
DOCUMENTS = ROOT / "data" / "documents"


@pytest.fixture(scope="module")
def report(engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> EvalReport:
    names = ", ".join(table.name for table in metadata.sorted_tables)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {names} CASCADE"))
    uow = SqlUnitOfWork(engine)
    load_seeds(uow, SEEDS)
    with uow.begin() as tx:
        version = tx.config.active_ruleset().version

    def no_classifier() -> None:
        raise AssertionError("a ruleset evaluation needs no LLM")

    evaluation = EvaluateAndActivate(
        uow=uow,
        extractor_for=lambda ruleset: SpacyExtractor(ruleset, SPACY_DEFAULT_TYPES),
        classifier_for=no_classifier,  # type: ignore[arg-type]
        judge_for=lambda prompt: StubJudge(),
        context=OffsetContextBuilder(max_sentence_chars=500),
        reports=FileReportStore(tmp_path_factory.mktemp("reports")),
        thresholds=load_thresholds(SEEDS / "eval_thresholds.json"),
        provider="stub",
        clock=FakeClock(),
    )
    return evaluation.execute("ruleset", str(version), activate=False)


def test_every_live_golden_case_is_well_formed() -> None:
    files = read_seed_files(SEEDS)
    assert len(files.golden) >= 500
    for case in files.golden:
        validate_golden_case(case)


def test_live_ruleset_passes_the_gate_on_the_live_golden_set(report: EvalReport) -> None:
    assert report.passed, report.reasons
    scores = {score.name: score.value for score in report.scores}
    assert scores["extraction_f1"] >= 0.95, "span detection fell below what was reached"
    assert scores["high_band_precision"] >= 0.98


def test_live_ruleset_finds_the_users_documents_almost_completely(report: EvalReport) -> None:
    per_type = report.scores[0].details["per_type"]
    assert isinstance(per_type, dict)
    for label in ("MONEY", "DATE", "LOC", "PERSON", "ORG"):
        assert per_type[label]["recall"] >= 0.93, (label, per_type[label])


def test_golden_set_did_not_shrink_against_the_committed_baseline(report: EvalReport) -> None:
    baseline = json.loads((ROOT / "eval_reports" / "baseline.json").read_text())
    assert report.golden_size >= baseline["golden_size"]


def test_demo_documents_keep_the_sizes_the_assignment_asks_for() -> None:
    files = read_seed_files(SEEDS)
    extractor = SpacyExtractor(
        files_ruleset(files.ruleset_version, files.patterns), SPACY_DEFAULT_TYPES
    )

    def count(name: str) -> int:
        body = (DOCUMENTS / f"{name}.txt").read_text(encoding="utf-8")
        part = DocumentPart(text=body, base_offset=0, first_page=1, first_sentence=1)
        return len(extractor.extract(part))

    assert 5 <= count("small") <= 10
    assert 20 <= count("medium") <= 50
    assert count("large") >= 100


def files_ruleset(version: int, patterns: list) -> "Ruleset":  # type: ignore[type-arg,name-defined]  # noqa: F821
    from docpipe.domain.config_models import Ruleset

    return Ruleset(version=version, patterns=patterns)
