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

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_golden_documents import annotations_for, extraction_case  # noqa: E402
from docpipe.application.evaluation.end_to_end import (  # noqa: E402
    DocumentScore,
    FinalToken,
    score_document,
    total,
)
from docpipe.domain.config_models import GoldenCase  # noqa: E402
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
    return parser.parse_args()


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
            line.update(at=datetime.now(UTC).isoformat(timespec="seconds"), note=args.note)
            out.write(json.dumps(line, ensure_ascii=False) + "\n")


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
            score = score_document(name, case, all_tokens(client, ids[name]))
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
    if args.log:
        append_log(args, documents)
    summed = total(scores)
    print(row(summed))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{stamp}-e2e-{args.prefix}.json"
    summary = {
        "created_at": stamp,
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
