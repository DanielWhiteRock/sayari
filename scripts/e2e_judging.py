"""The document judge step of scripts/e2e_eval.py: judge, summarise, calibrate, stamp."""

import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from docpipe.application.evaluation.document_judge import flow_total
from docpipe.application.evaluation.end_to_end import FinalToken
from docpipe.domain.document_judgement import DocumentJudgement, JudgeCounts
from docpipe.domain.errors import LlmError

ROOT = Path(__file__).resolve().parents[1]
JUDGE_PROMPT = ROOT / "seeds" / "document_judge_v1.md"
JudgeCall = Callable[[str, Sequence[FinalToken]], DocumentJudgement]


def git_commit(root: Path = ROOT) -> str:
    """The short hash of HEAD, with "-dirty" when the working tree has changes."""

    def git(*args: str) -> str:
        try:
            done = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=False
            )
        except OSError:
            return ""
        return done.stdout.strip()

    head = git("rev-parse", "--short", "HEAD") or "unknown"
    return f"{head}-dirty" if git("status", "--porcelain", "--untracked-files=no") else head


def counts_of(item: dict[str, Any]) -> JudgeCounts:
    return JudgeCounts.model_validate(item["counts"])


def judged(judgement: DocumentJudgement, correct_from: float) -> dict[str, Any]:
    counts = judgement.counts
    return {
        "score": counts.score,
        "correct": counts.is_correct(correct_from),
        "counts": counts.model_dump(),
        "usage": judgement.usage.model_dump(),
        "findings": judgement.findings.model_dump(mode="json"),
    }


def judge_one(
    judge: JudgeCall, text: str, tokens: Sequence[FinalToken], correct_from: float
) -> dict[str, Any]:
    """One document's judgement as report data; a failed call is recorded, not raised."""
    try:
        return judged(judge(text, tokens), correct_from)
    except LlmError as error:
        usage = error.usage.model_dump() if error.usage else None
        return {"error": f"{type(error).__name__}: {error}", "usage": usage}


def judge_all(
    judge: JudgeCall,
    documents: dict[str, tuple[str, list[FinalToken]]],
    workers: int,
    correct_from: float,
) -> dict[str, dict[str, Any]]:
    """Every document judged, a few at a time."""
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = {
            name: pool.submit(judge_one, judge, text, tokens, correct_from)
            for name, (text, tokens) in documents.items()
        }
        return {name: future.result() for name, future in futures.items()}


def judge_total(results: Sequence[dict[str, Any]], correct_from: float) -> dict[str, Any]:
    """The flow's score and correctness, with the judge's own cost and speed."""
    ok = [item for item in results if "counts" in item]
    usage = [item["usage"] for item in results if item.get("usage")]
    total = flow_total([counts_of(item) for item in ok])
    latencies = sorted(item["latency_ms"] for item in usage)
    return {
        "score": total.score,
        "correct": total.is_correct(correct_from),
        "correct_from": correct_from,
        "counts": total.model_dump(),
        "documents_judged": len(ok),
        "documents_failed": len(results) - len(ok),
        "documents_correct": sum(item["correct"] for item in ok),
        "input_tokens": sum(item["input_tokens"] for item in usage),
        "output_tokens": sum(item["output_tokens"] for item in usage),
        "latency_ms_total": sum(latencies),
        "latency_ms_max": latencies[-1] if latencies else 0,
    }


def calibration(pairs: Sequence[tuple[float, float]], correct_from: float) -> dict[str, Any] | None:
    """How well the judge's score tracks the annotation score (strict F1) per document."""
    if not pairs:
        return None
    gaps = [abs(judge - truth) for judge, truth in pairs]
    agree = sum((judge >= correct_from) == (truth >= correct_from) for judge, truth in pairs)
    return {
        "documents": len(pairs),
        "mean_abs_gap": sum(gaps) / len(gaps),
        "max_abs_gap": max(gaps),
        "correctness_agreement": agree / len(pairs),
    }
