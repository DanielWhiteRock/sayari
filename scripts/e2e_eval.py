"""Send annotated documents through the running API and score the final tokens.

    uv run python scripts/e2e_eval.py                       # the golden documents
    uv run python scripts/e2e_eval.py --documents data/heldout/round1/documents \\
        --annotations data/heldout/round1/annotations --prefix r1

Every document is submitted with POST /process, polled until it completes, and its tokens
are compared with the expected entities: was each found with the exact span, and did it get
an accepted label. A JSON report with every error is written next to the printed table.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_golden_documents import annotations_for, extraction_case  # noqa: E402
from docpipe.application.evaluation.document_judge import LlmDocumentJudge  # noqa: E402
from docpipe.application.evaluation.end_to_end import (  # noqa: E402
    DocumentScore,
    FinalToken,
    score_document,
    total,
)
from docpipe.domain.config_models import GoldenCase  # noqa: E402
from docpipe.infrastructure.llm.claude_cli_classifier import run_cli  # noqa: E402
from docpipe.infrastructure.llm.structured import (  # noqa: E402
    AnthropicStructuredLlm,
    ClaudeCliStructuredLlm,
)
from docpipe.infrastructure.settings import JudgeSettings  # noqa: E402
from e2e_judging import (  # noqa: E402
    JUDGE_PROMPT,
    JudgeCall,
    calibration,
    git_commit,
    judge_all,
    judge_total,
)
from golden_offsets import locate  # noqa: E402

GOLDEN = ROOT / "data" / "golden"
DONE = ("completed", "failed")


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--documents", type=Path, default=GOLDEN / "documents")
    parser.add_argument("--annotations", type=Path, default=GOLDEN / "annotations")
    parser.add_argument("--ground-truth", type=Path, default=GOLDEN / "ground_truth.json")
    parser.add_argument("--prefix", default="golden", help="document ids are <prefix>-<name>")
    parser.add_argument("--out", type=Path, default=ROOT / "eval_reports")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds for the whole run")
    parser.add_argument("--only", nargs="*", help="document names to run (default: all)")
    parser.add_argument("--log", type=Path, help="append one JSON line per document to this file")
    parser.add_argument("--note", default="", help="free text stored with each --log line")
    parser.add_argument("--no-judge", action="store_true", help="skip the document judge")
    judge = JudgeSettings()
    parser.add_argument("--judge-model", default=judge.judge_model, help="env JUDGE_MODEL")
    parser.add_argument(
        "--correct-from", type=float, default=judge.judge_correct_from,
        help="a document is correct at this judge score or above (env JUDGE_CORRECT_FROM)",
    )  # fmt: skip
    parser.add_argument(
        "--judge-provider", choices=["claude_cli", "anthropic"], default="claude_cli"
    )
    parser.add_argument("--judge-workers", type=int, default=4)
    parser.add_argument("--judge-timeout", type=float, default=600, help="seconds per judge call")
    return parser.parse_args()


def make_judge(args: argparse.Namespace) -> JudgeCall:
    """The document judge: one strong-model call per document, on the committed prompt."""
    if args.judge_provider == "anthropic":
        client = anthropic.Anthropic(max_retries=2, timeout=args.judge_timeout)
        llm: Any = AnthropicStructuredLlm(client, max_tokens=16000)
    else:
        llm = ClaudeCliStructuredLlm(run_cli, timeout_s=args.judge_timeout)
    prompt = JUDGE_PROMPT.read_text(encoding="utf-8")
    return LlmDocumentJudge(llm, prompt, args.judge_model).judge


def judge_row(name: str, result: dict[str, Any], truth: float | None) -> str:
    if "error" in result:
        return f"{name:<24} JUDGE FAILED: {result['error']}"
    usage = result["usage"]
    against = f"{truth:8.3f}" if truth is not None else " " * 8
    return (
        f"{name:<24}{result['score']:8.3f}{'yes' if result['correct'] else 'NO':>8}{against}"
        f"{usage['input_tokens']:>9}{usage['output_tokens']:>8}{usage['latency_ms'] / 1000:>8.1f}s"
    )


def golden_case(path: Path, args: argparse.Namespace, truth: dict[str, Any]) -> GoldenCase:
    text = path.read_text(encoding="utf-8")
    annotations, coarse = annotations_for(path.stem, truth, args.annotations)
    return GoldenCase.model_validate(extraction_case(text, locate(text, annotations), coarse))


def all_tokens(client: httpx.Client, document_id: str) -> list[FinalToken]:
    tokens: list[FinalToken] = []
    while True:
        page = client.get(
            f"/documents/{document_id}/tokens", params={"limit": 500, "offset": len(tokens)}
        ).json()
        tokens += [
            FinalToken.model_validate({k: item[k] for k in FinalToken.model_fields})
            for item in page["items"]
        ]
        if len(tokens) >= page["total"] or not page["items"]:
            return tokens


def wait_all(client: httpx.Client, ids: list[str], timeout: float) -> dict[str, dict[str, Any]]:
    deadline = time.monotonic() + timeout
    final: dict[str, dict[str, Any]] = {}
    shown = ""
    while len(final) < len(ids) and time.monotonic() < deadline:
        progress = []
        for document_id in ids:
            status = final.get(document_id) or client.get(f"/documents/{document_id}/status").json()
            if status["status"] in DONE:
                final[document_id] = status
            progress.append(f"{status['processed_count']}/{status['total_tokens']}")
        line = " ".join(progress)
        if line != shown:
            print(f"  [{datetime.now(UTC):%H:%M:%S}] {line}", flush=True)
            shown = line
        time.sleep(2)
    return final


def row(score: DocumentScore, seconds: float | None = None) -> str:
    took = f"{seconds:7.1f}s" if seconds is not None else " " * 8
    return (
        f"{score.document:<24}{score.expected:>5}{score.found_spans:>6}{score.right_labels:>6}"
        f"{score.unexpected:>6}{score.missed:>6}{score.needs_review:>6}"
        f"{score.span_f1:>8.3f}{score.label_accuracy:>8.3f}{score.strict_f1:>8.3f}{took}"
    )


def append_log(args: argparse.Namespace, documents: list[dict[str, Any]]) -> None:
    """Keep each document's scores and errors, so first-pass results are never overwritten."""
    keep = ["document", "expected", "found_spans", "right_labels", "unexpected", "missed"]
    keep += ["needs_review", "span_f1", "label_accuracy", "strict_f1", "errors"]
    with args.log.open("a", encoding="utf-8") as out:
        for item in documents:
            line = {key: item.get(key) for key in keep}
            line["judge_score"] = item.get("judge", {}).get("score")
            line.update(at=datetime.now(UTC).isoformat(timespec="seconds"), note=args.note)
            out.write(json.dumps(line, ensure_ascii=False) + "\n")


def run_judge(
    args: argparse.Namespace,
    cases: dict[str, GoldenCase],
    tokens: dict[str, list[Any]],
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Judge every completed document, add the result to its report entry, print the table."""
    print(f"judging {len(tokens)} documents with {args.judge_model}...", flush=True)
    results = judge_all(
        make_judge(args), {name: (cases[name].text, found) for name, found in tokens.items()},
        args.judge_workers, args.correct_from,
    )  # fmt: skip
    print(f"{'document':<24}{'judge':>8}{'correct':>8}{'annot':>8}{'in':>9}{'out':>8}{'time':>9}")
    pairs: list[tuple[float, float]] = []
    for item in documents:
        result = results.get(item["document"])
        if result is None:
            continue
        item["judge"] = result
        truth = item.get("strict_f1")
        if "score" in result and truth is not None:
            pairs.append((result["score"], truth))
        print(judge_row(item["document"], result, truth))
    summary = judge_total(list(results.values()), args.correct_from)
    print(
        f"{'FLOW TOTAL':<24}{summary['score']:8.3f}{'yes' if summary['correct'] else 'NO':>8}"
        f"   {summary['documents_correct']}/{summary['documents_judged']} documents correct"
    )
    return {
        "model": args.judge_model,
        "prompt": JUDGE_PROMPT.name,
        "total": summary,
        "correct_from": args.correct_from,
        "calibration": calibration(pairs, args.correct_from),
    }


def main() -> int:
    args = parse()
    truth = json.loads(args.ground_truth.read_text("utf-8")) if args.ground_truth.exists() else {}
    paths = [
        path
        for path in sorted(args.documents.glob("*.txt"))
        if not args.only or path.stem in args.only
    ]
    cases = {path.stem: golden_case(path, args, truth) for path in paths}
    ids = {name: f"{args.prefix}-{name}" for name in cases}
    with httpx.Client(base_url=args.api, timeout=60) as client:
        for name, case in cases.items():
            body = {"document_id": ids[name], "text": case.text, "force": True}
            client.post("/process", json=body).raise_for_status()
        print(f"submitted {len(cases)} documents; progress (processed/total per document):")
        final = wait_all(client, list(ids.values()), args.timeout)
        scores: list[DocumentScore] = []
        tokens: dict[str, list[Any]] = {}
        documents: list[dict[str, Any]] = []
        header = (
            f"{'document':<24}{'exp':>5}{'span':>6}{'label':>6}{'extra':>6}{'miss':>6}"
            f"{'review':>6}{'spanF1':>8}{'lblAcc':>8}{'strict':>8}{'classify':>8}"
        )
        print(header)
        for name, case in cases.items():
            status = final.get(ids[name])
            if status is None or status["status"] != "completed":
                print(f"{name:<24} NOT COMPLETED: {status and status['status']}")
                documents.append({"document": name, "status": status})
                continue
            tokens[name] = all_tokens(client, ids[name])
            score = score_document(name, case, tokens[name])
            scores.append(score)
            seconds = status["classification"]["duration_seconds"]
            print(row(score, seconds))
            documents.append(
                {
                    **score.model_dump(),
                    "span_f1": score.span_f1,
                    "label_accuracy": score.label_accuracy,
                    "strict_f1": score.strict_f1,
                    "status": status,
                }
            )
    summed = total(scores)
    print(row(summed))
    commit = git_commit()
    judging = None if args.no_judge else run_judge(args, cases, tokens, documents)
    if args.log:
        append_log(args, documents)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{stamp}-{commit}-e2e-{args.prefix}.json"
    summary = {
        "created_at": stamp,
        "commit": commit,
        "judge": judging,
        "prefix": args.prefix,
        "documents_run": len(cases),
        "documents_completed": len(scores),
        "total": {
            **summed.model_dump(exclude={"errors"}),
            "span_f1": summed.span_f1,
            "label_accuracy": summed.label_accuracy,
            "strict_f1": summed.strict_f1,
        },
        "documents": documents,
    }
    target.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"report: {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}")
    return 0 if len(scores) == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
