"""The judging step of the end-to-end evaluation script."""

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from docpipe.application.evaluation.end_to_end import FinalToken
from docpipe.domain.document_judgement import (
    DocumentFindings,
    DocumentJudgement,
    JudgeCounts,
    MissedEntity,
)
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import Category
from docpipe.domain.errors import LlmInvalidOutput, LlmTimeout
from e2e_judging import calibration, git_commit, judge_all, judge_one, judge_total

USAGE = LlmUsage(input_tokens=5000, output_tokens=400, latency_ms=12000)


def judgement(correct: int, extra: int, missed: int, usage: LlmUsage = USAGE) -> DocumentJudgement:
    lost = [MissedEntity(text="x", category=Category.PERSON, reason="r")] * missed
    return DocumentJudgement(
        findings=DocumentFindings(wrong=[], missed=lost),
        counts=JudgeCounts(entities=correct + extra, correct=correct, extra=extra, missed=missed),
        usage=usage,
    )


def test_a_judged_document_keeps_score_correctness_findings_and_usage() -> None:
    result = judge_one(lambda text, tokens: judgement(9, 0, 1), "text", [], 0.9)
    assert result["score"] == pytest.approx(18 / 19)
    assert result["correct"] is True
    assert judge_one(lambda text, tokens: judgement(9, 0, 1), "text", [], 0.95)["correct"] is False
    assert result["usage"] == {"input_tokens": 5000, "output_tokens": 400, "latency_ms": 12000}
    assert result["findings"]["missed"][0]["category"] == "PERSON"


def test_a_failed_judge_call_is_recorded_with_what_it_used() -> None:
    def fails(text: str, tokens: Sequence[FinalToken]) -> DocumentJudgement:
        raise LlmInvalidOutput("bad answer", usage=USAGE)

    result = judge_one(fails, "text", [], 0.9)
    assert result == {"error": "LlmInvalidOutput: bad answer", "usage": USAGE.model_dump()}

    def times_out(text: str, tokens: Sequence[FinalToken]) -> DocumentJudgement:
        raise LlmTimeout("slow")

    assert judge_one(times_out, "t", [], 0.9)["usage"] is None


def test_every_document_is_judged_with_its_own_text() -> None:
    seen: list[str] = []

    def judge(text: str, tokens: Sequence[FinalToken]) -> DocumentJudgement:
        seen.append(text)
        return judgement(len(text), 0, 0)

    results = judge_all(judge, {"a": ("one", []), "b": ("three", [])}, workers=2, correct_from=0.9)
    assert sorted(seen) == ["one", "three"]
    assert results["a"]["counts"]["correct"] == 3
    assert results["b"]["counts"]["correct"] == 5


def test_the_total_is_the_flow_score_with_the_judge_cost() -> None:
    slow = LlmUsage(input_tokens=1000, output_tokens=100, latency_ms=30000)
    results = [
        judge_one(lambda t, k: judgement(10, 0, 0), "", [], 0.9),
        judge_one(lambda t, k: judgement(5, 5, 5, slow), "", [], 0.9),
        {"error": "LlmTimeout: slow", "usage": None},
    ]
    total = judge_total(results, 0.9)
    assert total["score"] == pytest.approx(30 / 40)
    assert total["correct"] is False
    assert total["correct_from"] == 0.9
    assert judge_total(results, 0.7)["correct"] is True
    assert total["documents_judged"] == 2
    assert total["documents_failed"] == 1
    assert total["documents_correct"] == 1
    assert (total["input_tokens"], total["output_tokens"]) == (6000, 500)
    assert (total["latency_ms_total"], total["latency_ms_max"]) == (42000, 30000)


def test_calibration_compares_the_judge_with_the_annotations() -> None:
    assert calibration([], 0.9) is None
    assert calibration([(0.8, 0.95)], 0.75)["correctness_agreement"] == 1.0  # type: ignore[index]
    result = calibration([(1.0, 0.95), (0.8, 0.95), (0.5, 0.6)], 0.9)
    assert result is not None
    assert result["documents"] == 3
    assert result["mean_abs_gap"] == pytest.approx((0.05 + 0.15 + 0.1) / 3)
    assert result["max_abs_gap"] == pytest.approx(0.15)
    assert result["correctness_agreement"] == pytest.approx(2 / 3)


def test_the_commit_is_marked_dirty_when_tracked_files_changed(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c")
    head = git_commit(tmp_path)
    assert len(head) >= 7 and not head.endswith("-dirty")
    (tmp_path / "f.txt").write_text("b")
    assert git_commit(tmp_path) == f"{head}-dirty"
    assert git_commit(tmp_path / "missing") == "unknown"
