# Error handling and recovery

The rule behind every case: a change either commits completely or did not happen,
and anything not committed is redone. Redoing is always safe because every write
is conditional or keyed.

## Error taxonomy

| Error | Detected by | Action | State afterwards |
|---|---|---|---|
| Invalid request (bad JSON, missing field, bad `document_id`) | API validation | 422 | Nothing written |
| Body over 10 MB | API | 413 | Nothing written |
| Database unreachable (API) | API | 503 with retry-after | Nothing written |
| Database unreachable (worker, orchestrator) | Connection error | Retry with backoff; exit if it outlasts the lease | Lease expires, job re-claimed later |
| Worker killed or crashed | Orchestrator sees an expired lease | Re-spawn; `attempts + 1` | Resumes from checkpoint or pending tokens |
| Job reaches attempt limit | Worker at claim time | Job `failed`, run `failed`, `last_error` set | Retry with `POST /process` (same text) |
| LLM timeout | Adapter | Retry with backoff within the retry budget | `llm_calls.outcome = timeout` per try |
| LLM rate limit (429) | Adapter | Wait for retry-after, then retry | `outcome = rate_limited` |
| LLM overloaded or server error (5xx) | Adapter | Retry with backoff | `outcome = error` |
| LLM output fails Pydantic validation | Worker | Retry once, then treat as below threshold (escalate) | `outcome = invalid_output` |
| LLM refuses | Adapter (`stop_reason` is refusal) | Treat as below threshold (escalate) | `outcome = refused` |
| LLM returns a category outside the enum | Pydantic | Same as invalid output | `outcome = invalid_output` |
| Retry budget spent for a batch | Worker | Tokens `failed`, `failed_count` goes up, job continues | Retry with `POST /process` |
| LLM authentication error (bad or missing key) | Adapter | No retry; job `failed` immediately with a clear message | Fix the key, then retry |
| Late write from a superseded run | Guard on every write | Write affects zero rows; worker exits | No stale data |
| Unknown exception in a worker | Top-level handler | Log with run and job ids, exit non-zero | Lease expires, job re-claimed |

## LLM call handling

```mermaid
flowchart TD
    A[Batch of pending tokens at tier N] --> B[Call LLM]
    B -->|success| C{Output valid?}
    B -->|timeout, 429, 5xx| D{Retry budget left?}
    B -->|auth error| X[Job failed, no retry]
    D -->|yes| E[Backoff, honour retry-after] --> B
    D -->|no| F[Tokens failed, failed_count + 1]
    C -->|no, first time| B
    C -->|no, second time| G[Escalate: tier + 1]
    C -->|yes| H{Confidence at or above threshold?}
    H -->|yes| I[classified]
    H -->|no| G
    G -->|tier exists| A
    G -->|past top tier| J[needs_review: best answer kept, or UNKNOWN if none]
```

Every try is recorded in `llm_calls` with its outcome, so cost and failure rates
include the retries.

## Crash recovery (partial rerun)

```mermaid
sequenceDiagram
    participant K1 as Classification worker (first)
    participant P as Postgres
    participant O as Orchestrator
    participant K2 as Classification worker (second)

    K1->>P: commits batches: 30 of 100 tokens final
    Note over K1: SIGKILL
    Note over P: lease_expires_at passes
    O->>P: poll: running job with expired lease
    O->>K2: spawn worker classify
    K2->>P: claim job, attempts = 2, started_at unchanged
    K2->>P: select pending tokens of this run (70)
    K2->>P: commits batches until none pending
    K2->>P: job succeeded, run completed
```

The 30 finished tokens are never read for work again. No extraction runs, because
the extraction job is already `succeeded`.

## Full rerun

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant P as Postgres
    participant W as Old worker (if any)

    C->>A: POST /process (changed text, or force)
    A->>P: one tx: new run, repoint current_run_id, old run superseded,<br/>old jobs cancelled, old tokens + calls + traces deleted,<br/>new extraction job pending
    A-->>C: 202 new run_id, run_number + 1
    W->>P: write guarded by "my job is running and I hold the lease"
    P-->>W: zero rows
    Note over W: exits
```

Readers switch from the old run to the new one atomically. There is no moment at
which old and new tokens are both visible.

## The assignment's three failure scenarios

**1. Classification crashes after classifying a token but before persisting.**
The call and its trace were committed when the LLM answered, so the spend is on
record. The token results were not committed, so those tokens are still `pending`
and are classified again on resume. The update is conditional on
`status = 'pending'`, so a duplicate result cannot overwrite a final one. Cost of
this failure: one repeated batch.

**2. Extraction crashes mid-way (some tokens written, others not).**
Tokens are committed per part together with `jobs.checkpoint`. The restarted
worker continues after the checkpoint. If the crash fell between writing a part
and the checkpoint, the part is extracted again and the unique key on
`(run_id, char_start, char_end)` absorbs the duplicates. Classification cannot
start early, because its job is only created in the transaction that marks
extraction `succeeded`.

**3. Database temporarily unavailable.**
The API answers 503 and has written nothing. Workers retry the connection with
backoff; an in-flight LLM result that cannot be saved is dropped and redone
later. If the outage outlasts the lease, the worker exits and the orchestrator
re-spawns the job when the database is back. No state lives outside Postgres, so
nothing can be inconsistent when it returns.

## A request stopped before it was queued

`POST /process` writes the validated body to `<REQUESTS_DIR>/<request_id>.json`
(temp file, fsync, rename; folder 0700, file 0600) before its transaction. The same
transaction that queues the run inserts a `requests` row (file name, `source` api or
replay, run). So a file with no row is a request the process stopped between the two.

| Case | What happens |
|---|---|
| The submission fails with an error the client sees (database down, data refused) | The file is deleted: the client may send newer text, and replaying the old one later would undo it |
| The file cannot be written (disk full, permissions) | 503 `request_not_saved`, nothing stored, critical `request file not written` |
| The API stops after the file, before the commit | On the next start the lifespan replays it: same validation, `source = replay` |
| The file was already recorded | Left alone; replaying twice gives one request and one run (the request id is the key, submission is idempotent) |
| The file is not a valid request (truncated, bad id, blank text, bad name) | Moved to `rejected/`, critical `request replay rejected` |
| One file fails for another reason | Moved to `rejected/` (critical); the other files still replay |
| The database is down at start | Critical `request replay failed`; the API still starts and the files wait for the next start |

Replay assumes one API process owns the folder (Compose runs one). With several, two
could replay the same file at once; that would need an advisory lock around replay.

Files of finished runs are deleted by `DELETE /admin/request-files?status=completed`
(also `failed`, `superseded`); a run in progress always keeps its file. The file is a
copy for replay and audit: Postgres stays the queue and the source of truth.

## What recovery does not cover

- A token whose every retry fails stays `failed` until someone retries the run.
- Duration after a crash includes the downtime (see the durations section of the
  design spec).
- A crash loses at most the batch in flight, not zero work.
