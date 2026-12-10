"""Analyse the pipeline's log files: counts per event, criticals, stage timings.

    uv run python scripts/analyse_logs.py --log-dir logs [--out DIR] [--check]

--out writes events.csv, levels.csv, criticals.csv and timings.csv (for the report).
--check exits 1 when any line is critical, so a run can be gated on it; 2 when the
folder is missing.
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from docpipe.infrastructure.log_analysis import LogSummary, analyse_folder


def write_csv(path: Path, rows: Sequence[BaseModel], header: Sequence[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writeheader()
        writer.writerows(row.model_dump() for row in rows)


def write_all(summary: LogSummary, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "events.csv", summary.events, ["process", "event", "level", "count"])
    header = ["timestamp", "process", "event", "run_id", "document_id", "detail"]
    write_csv(out / "criticals.csv", summary.criticals, header)
    write_csv(out / "timings.csv", summary.timings, ["event", "count", "median_ms", "max_ms"])
    with (out / "levels.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["level", "count"])
        writer.writerows(sorted(summary.by_level.items()))


def report(summary: LogSummary) -> None:
    levels = ", ".join(f"{level} {count}" for level, count in sorted(summary.by_level.items()))
    print(f"{summary.lines} lines ({summary.unparsed} not JSON): {levels or 'none'}")
    for row in summary.timings:
        print(f"  {row.event}: {row.count}x, median {row.median_ms} ms, max {row.max_ms} ms")
    for item in summary.criticals:
        print(f"CRITICAL {item.timestamp} {item.process} {item.event} {item.run_id} {item.detail}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="exit 1 if any line is critical")
    args = parser.parse_args(argv)
    if not args.log_dir.is_dir():
        print(f"no log folder at {args.log_dir}", file=sys.stderr)
        return 2
    summary = analyse_folder(args.log_dir)
    report(summary)
    if args.out:
        write_all(summary, args.out)
    return 1 if args.check and summary.criticals else 0


if __name__ == "__main__":
    sys.exit(main())
