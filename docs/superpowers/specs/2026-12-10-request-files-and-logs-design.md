# Request files, replay, stage logs and critical-error monitoring — short design

Date: 2026-12-10. Prompts 21–23. Approved by Daniel in conversation ("yes go a head").
Items marked **(call)** were decided by the agent and are open to correction.

## Intent

Make intake verifiable and the pipeline debuggable: every request is validated, kept as
a file until it is safely in the database, replayed if the process stopped before that,
and every stage leaves a log line a person can follow. Critical errors are found by a
check that can fail CI or a cron job, and the log analysis appears in the report.

## Goals

1. Validation at the door: the existing checks plus empty or whitespace-only text
   (422) and a body that is not `application/json` (415). A replayed file goes through
   the same schema.
2. Request file as a replay and audit copy (chosen by Daniel over an inbox design).
   The API writes `<REQUESTS_DIR>/<request_id>.json` (temp file, fsync, rename; folder
   0700, file 0600) before the database transaction. Postgres stays the queue and the
   source of truth.
3. Where a run came from: a `requests` table **(call — instead of columns on `runs`,
   because an unchanged resubmission returns the existing run, so one run can have
   several requests)**: `id`, `document_id`, `run_id`, `file_name`, `source`
   (`api` | `replay`), `received_at`, `file_deleted_at`. Written in the submission's
   transaction.
4. Replay on API startup: a file with no `requests` row is submitted again with source
   `replay`. Submission is already idempotent (same text returns the same run), so a
   replay cannot duplicate work. A file that fails validation is moved to
   `<REQUESTS_DIR>/rejected/` and logged as critical.
5. `DELETE /admin/request-files?status=completed` (admin token): deletes the files of
   requests whose run has that status (`completed` or `failed`; anything else is 422),
   sets `file_deleted_at`, returns `{"deleted": n}`. A file of a run still in progress is
   never deleted.
6. Logs to file: every process writes JSON lines to standard output and to
   `<LOG_DIR>/<process>.log` (`api`, `orchestrator`, `worker`). **(call)** No in-process
   rotation: several worker processes append to one file, so the handler reopens the
   file when it is moved (`WatchedFileHandler`) and rotation is left to logrotate.
   Every line carries the bound ids (`document_id`, `run_id`, `job_id`, `stage`) and
   never document text, token text or keys.
7. Stage events: request accepted, request file written, replayed, rejected, deleted;
   extraction started and finished (token count); classification batch (tier, calls,
   latency); LLM retry and rate limit; LLM retry budget used up; job failed or retried;
   lease lost; database unavailable.
8. Critical-error monitor: `scripts/analyse_logs.py` reports counts by level, event and
   stage, the slowest stages, and every critical line. **(call)** Critical means level
   `critical`, used only for: a job failed for good, database unavailable, a request
   file that could not be written, a replay rejected, LLM retries used up. `make
   logs-check` exits 1 when there is any.
9. The analysis is written as CSV and shown in the dashboard artifact ("Logs and
   errors"), from a real run.

## Non-goals

- A log shipper, a metrics server or alert delivery (the check's exit code is the hook).
- Moving the queue out of Postgres.

## Anti-goals

- Document text in a log line, or a request file in a log folder or in git.
- A replay that creates a second run for an unchanged document.
- Deleting a file whose run could still need a replay.

## Approaches considered

- Request file as the inbox that drives processing: rejected by Daniel; it duplicates
  what the Postgres transaction already guarantees and adds a loader to run and watch.
- Columns on `runs` for the file and source: rejected (see goal 3).
- Rotating file handler per process: rejected (see goal 6).

## Left to the builder

Names of the new modules, exact event names, CSV columns of the analysis.
