"""Command: score a configuration version against the golden set; optionally activate it.

    python -m docpipe.entrypoints.evaluate --kind ruleset --version 2 --activate

Exit code 0 when the gate passes, 1 when it fails, 2 when the version does not exist.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from docpipe.domain.errors import InvalidConfig
from docpipe.entrypoints.wiring_eval import build_evaluation, report_store
from docpipe.infrastructure.db.engine import create_engine_from
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evaluate", description=__doc__.splitlines()[0])
    parser.add_argument("--kind", required=True, choices=["prompt", "ruleset", "ladder"])
    parser.add_argument("--version", required=True, help="version number; prompt id or name:n")
    parser.add_argument("--activate", action="store_true", help="activate the draft if it passes")
    parser.add_argument("--save-baseline", action="store_true", help="also save as baseline.json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    settings = Settings()
    uow = SqlUnitOfWork(create_engine_from(settings))
    try:
        report = build_evaluation(settings, uow).execute(args.kind, args.version, args.activate)
    except InvalidConfig as error:
        print(str(error), file=sys.stderr)
        return 2
    store = report_store(settings)
    if args.save_baseline:
        store.save_baseline(report)
    summary = {
        "passed": report.passed,
        "activated": report.activated,
        "reasons": report.reasons,
        "scores": {score.name: round(score.value, 4) for score in report.scores},
        "judge_agreement": report.judge_agreement,
        "golden_size": report.golden_size,
        "report": str(store.path_for(report)),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
