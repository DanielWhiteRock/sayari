# Request files, replay, stage logs and monitoring — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every request is validated, kept as a file until it is in the database, replayed after a crash, traceable to its file, deletable once processed; every stage logs to file; critical errors fail a check and appear in the report.

**Architecture:** The API writes the request file, then submits in one transaction that also inserts a `requests` row. API startup replays files without a row. Application code logs through the standard-library `logging` module (structlog is forbidden there); infrastructure renders every line, structlog or stdlib, as one JSON format to stdout and `<LOG_DIR>/<process>.log`. A pure analysis module reads those files.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy Core, Alembic, structlog, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-request-files-and-logs-design.md`

## Global Constraints

- No file over 400 lines; tests about 70% of Python lines (`make limits`).
- mypy strict; Pydantic at boundaries; `make layers` (application and domain import no structlog, fastapi, sqlalchemy).
- Never log document text, token text or keys. Request files live only in `REQUESTS_DIR`.
- Fix and build test-first; `make check` green before each commit.
- Commit messages end with the session's two attribution lines.

## Review Focus

1. A request file whose JSON is truncated (crash mid-write) — replay must not crash startup: the temp-then-rename write means only complete files have the final name; leftover `*.tmp` files are ignored and removed on startup.
2. Two API replicas replaying the same file at startup — the second submission returns the same run (idempotent) and the `requests` insert uses the file's request id as primary key, so the second insert is a no-op.
3. A delete request while the run is still classifying — its file is kept.
4. A log line built from an exception message — `error_fields` keeps only the type; a test asserts the document text never appears in any log file after a full run.
5. `LOG_DIR` not writable — the process still starts and logs to stdout, with one warning.

---

### Task 1: Validation at the door

**Files:** Modify `src/docpipe/entrypoints/api/schemas.py`, `src/docpipe/entrypoints/api/routes_documents.py`. Test `tests/integration/api/test_process_validation.py`.

- [ ] Tests: `test_empty_or_blank_text_is_rejected` (`""`, `"  \n"` → 422, code `validation_error`); `test_a_body_that_is_not_json_is_unsupported` (`content-type: text/plain` → 415, code `unsupported_media_type`).
- [ ] Watch both fail. Implement: `storable_text` raises for `not value.strip()`; a dependency `require_json(request)` on `POST /process` raises 415 unless the media type is `application/json`; add `415: "unsupported_media_type"` to `HTTP_CODES`.
- [ ] Pass, commit.

### Task 2: Logs to stdout and file, one JSON format

**Files:** Modify `src/docpipe/infrastructure/logging.py`, `settings.py` (`log_dir: Path = Path("logs")`, `requests_dir: Path = Path("requests")`), the three entrypoints. Test `tests/unit/test_logging.py`.

**Produces:** `configure_logging(process: str, log_dir: Path | None, level: int = logging.INFO) -> None`.

- [ ] Tests: `test_structlog_and_stdlib_lines_reach_the_file_as_json` (both a structlog and a `logging.getLogger("docpipe.x").info("ev", extra={"n": 1})` line land in `<tmp>/api.log`, each `json.loads` with `event`, `level`, `timestamp`, bound `document_id`); `test_an_unwritable_log_dir_falls_back_to_stdout` (a file path as `log_dir`: no exception, a warning line on stdout).
- [ ] Implement with `structlog.stdlib.ProcessorFormatter` (shared processors: contextvars, level, ISO UTC time, `ExtraAdder`), handlers `StreamHandler(sys.stdout)` and `WatchedFileHandler(log_dir / f"{process}.log")`. Entrypoints call it with `"api"`, `"orchestrator"`, `"worker"`.
- [ ] Pass, commit.

### Task 3: `requests` table and repository

**Files:** Modify `tables.py`, `records.py` (`NewRequest`, `RequestRecord`), `repositories.py` (`RequestRepository`, `Transaction.requests`), `uow.py`, `tests/support/app_extra.py` (memory version). Create `src/docpipe/infrastructure/db/request_repo.py`, migration `0003_requests.py`. Test `tests/integration/db/test_request_repo.py`.

**Produces:** `RequestSource` enum (`api`, `replay`) in `domain/enums.py`; `RequestRepository.add(new: NewRequest) -> bool` (False if the id exists), `known_ids(ids: Collection[UUID]) -> set[UUID]`, `files_for_status(status: RunStatus) -> list[RequestRecord]` (file not yet deleted), `mark_deleted(ids: Collection[UUID], now: datetime) -> None`.

- [ ] Tests: add twice returns True then False; `known_ids`; `files_for_status(COMPLETED)` excludes deleted and other statuses; deleting the document cascades. Also a schema test that `alembic upgrade head` matches `tables.py` (existing `test_schema.py` pattern).
- [ ] Implement; columns `id uuid pk, document_id text fk documents on delete cascade, run_id uuid fk runs on delete cascade, file_name text not null, source text check, received_at, file_deleted_at null`, index on `run_id`.
- [ ] Pass, commit.

### Task 4: Request file store

**Files:** Create `src/docpipe/infrastructure/request_files.py`; port `RequestFiles` in `domain/ports.py`. Test `tests/unit/test_request_files.py`.

**Produces:** `RequestFileStore(root: Path)` with `write(request_id: UUID, body: dict[str, object]) -> str` (file name), `read(name: str) -> bytes`, `pending() -> list[str]` (final names only, removes `*.tmp`), `delete(name: str) -> None` (missing is fine), `reject(name: str) -> None` (moves to `rejected/`).

- [ ] Tests: write then read round-trips; folder mode 0700 and file mode 0600; a `.tmp` leftover is not listed and is removed; delete twice is fine; reject moves the file.
- [ ] Implement write as temp file in the same folder, `fsync`, `os.replace`.
- [ ] Pass, commit.

### Task 5: Submission records where the run came from

**Files:** Modify `application/submission.py` (`execute(document_id, text, force=False, origin: RequestOrigin | None = None)`; `RequestOrigin(request_id, file_name, source)` in `domain/records.py`), `routes_documents.py`. Test `tests/integration/api/test_process_request_files.py`, unit in `tests/unit/application/test_submission_origin.py`.

- [ ] Tests: `POST /process` leaves `<requests_dir>/<request_id>.json` whose JSON equals the body, and a `requests` row with that file, source `api`, the returned run; resubmitting the same text adds a second row for the same run; when the file cannot be written the response is 503 `request_not_saved` and a `critical` line `request file not written` is logged.
- [ ] Implement: route makes `uuid4()`, writes the file (store from `app.state`), then submits with the origin; logs `request accepted` (document_id, run_id, request_id, action).
- [ ] Pass, commit.

### Task 6: Replay on startup

**Files:** Create `application/request_replay.py` (`ReplayRequests(uow, files, clock).execute() -> ReplayReport(replayed, rejected)`), modify `app.py` (lifespan runs it once; database down → logged critical, API still starts). Test `tests/integration/api/test_request_replay.py`.

- [ ] Tests: a file with no row is submitted with source `replay` and its document becomes processable; a file whose row exists is left alone; an invalid file (bad JSON, schema failure) is moved to `rejected/` with a `critical` `request replay rejected`; replaying twice creates one run (Review Focus 2).
- [ ] Implement: validation through `ProcessRequest.model_validate_json`; the application layer receives parsed values through a small callback so it does not import the API schema.
- [ ] Pass, commit.

### Task 7: Delete processed request files

**Files:** Create `entrypoints/api/routes_request_files.py`, `application/request_cleanup.py` (`DeleteRequestFiles(uow, files, clock).execute(status: RunStatus) -> int`). Test `tests/integration/api/test_request_files_delete.py`.

- [ ] Tests: without token 401; `status=completed` deletes only completed runs' files and returns `{"deleted": n}`; a classifying run's file stays (Review Focus 3); `status=pending` → 422; second call returns 0; rows get `file_deleted_at`.
- [ ] Implement; logs `request files deleted` with count and status.
- [ ] Pass, commit.

### Task 8: Stage events

**Files:** `application/extraction.py`, `classification.py`, `classification_batch.py`, `llm_retry.py`, `job_failure.py`, `entrypoints/worker.py`, `orchestrator.py`, `api/errors.py`. Test `tests/unit/application/test_stage_events.py`, `tests/scenarios/test_log_privacy.py`.

- [ ] Tests (with `caplog` on the stdlib loggers): extraction logs `extraction started` / `extraction finished` with `tokens`; a classification batch logs `classification batch` with `tier`, `calls`, `ms`; a rate-limited retry logs `llm retry` with `outcome`; an exhausted budget logs `critical` `llm retries used up`; a job failing for good logs `critical` `job failed`; `database unavailable` becomes `critical`. Privacy: after a scenario run, no log file contains any document's text or token text.
- [ ] Implement with `logging.getLogger(__name__)`; fields only ids, counts, durations, outcomes.
- [ ] Pass, commit.

### Task 9: Log analysis and the check

**Files:** Create `src/docpipe/infrastructure/log_analysis.py` (`analyse(lines: Iterable[str]) -> LogSummary`), `scripts/analyse_logs.py` (`--log-dir`, `--out` for CSVs, `--check`), Makefile `logs-check`. Test `tests/unit/test_log_analysis.py`.

**Produces:** `LogSummary(by_level, by_event, by_stage, critical: list[dict], slowest: list[dict], unreadable: int)`; CSVs `log_events.csv`, `log_critical.csv`, `log_stages.csv`.

- [ ] Tests: counts by level and event; a non-JSON line counts as unreadable, not a crash; critical lines listed with time, event, ids; `--check` exits 1 with a critical line and 0 without.
- [ ] Implement, pass, commit.

### Task 10: Compose, config, docs

- [ ] `docker-compose.yml`: named volume `requests` on `api` at `/app/requests`; bind `./logs:/app/logs` on `api` and `orchestrator`; `.env.example` `LOG_DIR`, `REQUESTS_DIR`; `.gitignore` `logs/`, `requests/`.
- [ ] Docs: `04` (request file and replay path, failure before commit), `06` (log files, events, critical list, `make logs-check`), `07` (new route, `RequestRepository`, `RequestFiles`), README section, `decisions-log.md` rulings.
- [ ] `make check`, commit.

### Task 11: Real run and report

- [ ] Rebuild the stack, run `make demo` (includes kill-and-resume) plus a request-file replay demo (stop API between file and commit is simulated by placing a file, then restarting), run `scripts/analyse_logs.py --out`, add a "Logs and errors" section to the dashboard from the CSVs.
