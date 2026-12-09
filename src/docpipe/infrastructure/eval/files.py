"""Evaluation files: thresholds from the repository, reports as JSON in a directory."""

import os
import re
from pathlib import Path

from docpipe.application.evaluation.models import EvalReport, Thresholds

BASELINE = "baseline.json"


def load_thresholds(path: Path) -> Thresholds:
    return Thresholds.model_validate_json(path.read_text(encoding="utf-8"))


class FileReportStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def path_for(self, report: EvalReport) -> Path:
        stamp = report.created_at.strftime("%Y%m%dT%H%M%SZ")
        version = re.sub(r"[^A-Za-z0-9._-]", "_", report.version)[:80]
        return self._directory / f"{stamp}-{report.kind}-{version}.json"

    def save(self, report: EvalReport) -> None:
        self._write(self.path_for(report), report)

    def save_baseline(self, report: EvalReport) -> None:
        self._write(self._directory / BASELINE, report)

    def baseline(self) -> EvalReport | None:
        """The committed baseline report, or None if there is none yet."""
        path = self._directory / BASELINE
        if not path.exists():
            return None
        return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))

    def _write(self, path: Path, report: EvalReport) -> None:
        """Write to a temporary file and rename, so a reader never sees half a report."""
        self._directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
