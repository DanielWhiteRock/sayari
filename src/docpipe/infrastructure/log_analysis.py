"""Read the JSON log files back into a summary: events, levels, criticals and stage timings.

One file per process (api.log, orchestrator.log, worker.log), one JSON object per line.
A line that is not JSON (a stray traceback) is counted as unparsed, never guessed at.
"""

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

IDS = ("event", "level", "timestamp", "run_id", "document_id", "logger")


class EventCount(BaseModel):
    process: str
    event: str
    level: str
    count: int


class CriticalLine(BaseModel):
    timestamp: str
    process: str
    event: str
    run_id: str
    document_id: str
    detail: str


class Timing(BaseModel):
    event: str
    count: int
    median_ms: int
    max_ms: int


class LogSummary(BaseModel):
    lines: int = 0
    unparsed: int = 0
    by_level: dict[str, int] = {}
    events: list[EventCount] = []
    criticals: list[CriticalLine] = []
    timings: list[Timing] = []


def parse(raw: str) -> dict[str, object] | None:
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) and "event" in value else None


def critical_of(process: str, entry: dict[str, object]) -> CriticalLine:
    detail = " ".join(f"{key}={value}" for key, value in entry.items() if key not in IDS)
    return CriticalLine(
        timestamp=str(entry.get("timestamp", "")),
        process=process,
        event=str(entry["event"]),
        run_id=str(entry.get("run_id", "")),
        document_id=str(entry.get("document_id", "")),
        detail=detail,
    )


def summarise(entries: Iterable[tuple[str, str]]) -> LogSummary:
    """Summarise (process, raw line) pairs. Blank lines are skipped."""
    summary = LogSummary()
    events: Counter[tuple[str, str, str]] = Counter()
    durations: defaultdict[str, list[int]] = defaultdict(list)
    for process, raw in entries:
        if not raw.strip():
            continue
        summary.lines += 1
        entry = parse(raw)
        if entry is None:
            summary.unparsed += 1
            continue
        event, level = str(entry["event"]), str(entry.get("level", "unknown"))
        events[(process, event, level)] += 1
        if level == "critical":
            summary.criticals.append(critical_of(process, entry))
        ms = entry.get("ms")
        if isinstance(ms, int | float) and not isinstance(ms, bool):
            durations[event].append(int(ms))
    levels: Counter[str] = Counter()
    for (process, event, level), count in sorted(events.items()):
        summary.events.append(EventCount(process=process, event=event, level=level, count=count))
        levels[level] += count
    summary.by_level = dict(levels)
    summary.timings = [
        Timing(
            event=event,
            count=len(values),
            median_ms=round(statistics.median(values)),
            max_ms=max(values),
        )
        for event, values in sorted(durations.items())
    ]
    return summary


def analyse(process: str, lines: Iterable[str]) -> LogSummary:
    return summarise((process, raw) for raw in lines)


def analyse_folder(folder: Path) -> LogSummary:
    """Every *.log file in the folder; the file name is the process name."""
    files = sorted(folder.glob("*.log"))
    return summarise(
        (path.stem, raw)
        for path in files
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines()
    )
