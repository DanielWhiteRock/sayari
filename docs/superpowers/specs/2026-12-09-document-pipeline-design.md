# Document processing pipeline — design

Date: 2026-12-09
Source: `Senior_SWE_Home_Assignment.pdf` (take-home, senior SWE)

Items marked **(call)** were decided by the agent, not by Daniel, and are open to
correction. Everything else was decided in conversation.

## 1. Intent

Build, from scratch, a pipeline that takes a text document, extracts candidate
entities ("tokens") with NLP, and classifies each token into a business category
with an LLM. It is a take-home assignment: half written design, half working proof
of concept. The most important thing is answering the assignment's business
requirements; the engineering standards below serve that.

The four business requirements:

1. Pipeline stages (extraction, classification, API) can scale independently.
2. Reruns: resume after a partial failure, and reprocess a document from scratch.
3. Durations: extraction and classification time per document.
4. Engineers can run and test everything locally.

## 2. Goals, non-goals, anti-goals

**Goals**

- All six demo scenarios work: happy path, live progress, kill-and-resume, full
  rerun, three documents concurrently, token queries.
- The API matches the assignment: port 8080, `POST /process`,
  `GET /documents/{id}/status`, `GET /documents/{id}/tokens?classification=`.
- The evaluator can run everything with one command and no API keys.
- Researchers and product people can change entity ruler patterns, prompts, the
  escalation ladder and the golden set without a deploy.
- Classification cost is controlled: rules first, then cheap model, then more
  context and a bigger model only when needed.
- Every prompt given to the AI agent is committed (`docs/ai-prompts.md`).

**Non-goals**

- Kubernetes manifests, a message broker, a UI, authentication.
- A real path for documents over 10 MB (described on paper only).
- Continuous evaluation of production traffic (described as future work).
- A graceful "cancel" feature. Crash safety is the feature; the demo uses `SIGKILL`.

**Anti-goals** (would make this a failure even if it runs)

- State that lives in two systems and can disagree.
- A resume that re-extracts or re-classifies finished tokens.
- A full rerun that leaves tokens from the previous run visible.
- A config edit by a non-developer that silently degrades results.
- Code another developer or agent can break without a check failing.

## 3. Constraints

- Python, Postgres, Docker Compose.
- SOLID. One responsibility per file and per function. No file over 400 lines.
- Fully type-safe: mypy strict, Pydantic models at every boundary.
- By line count, roughly 30% product code and 70% tests.
- LLM side: Pydantic objects in and out, a structured evaluation process including
  an LLM judge, traces stored locally with full inputs and outputs.
- Guard rails enforced by an automated check command (and CI): mypy strict, lint,
  400-line limit, test-to-code ratio, coverage floor, layer-boundary (import)
  rules. **(call)** on the exact tools.

## 4. Approaches

How stages coordinate was the main decision.

| Option | How it works | Trade-off |
|---|---|---|
| **A. Postgres as store and queue (chosen)** | Work items are rows; workers claim them with `FOR UPDATE SKIP LOCKED` and a lease | Single source of truth, no dual writes, resume is "restart the worker". Gives up broker-level throughput; a queue interface keeps a later swap open |
| B. Postgres plus a broker | Stages exchange messages via RabbitMQ or Redis | Two systems to keep consistent (needs an outbox), more infrastructure and more failure cases |
| C. Workflow engine (Temporal) | Engine owns retries and reruns | Heavy locally, and hides the reasoning the assignment grades |

Daniel picked A, with this execution model: **the unit of work is one stage of one
document**. In production that is one pod (a Kubernetes Job) per unit. Locally an
orchestrator process spawns one subprocess per unit. The same command runs in both:
`worker extract|classify --job-id <id>`. Subprocesses were chosen over in-process
workers so that killing a worker leaves the API up and the demo can show stalled
progress, then resumption.

Independent scaling follows from this: each stage is its own entrypoint with its
own concurrency limit, and the API is a separate service.

## 5. Architecture

```mermaid
flowchart LR
    client -->|HTTP 8080| api[API service]
    api -->|create run + extraction job| pg[(Postgres)]
    orch[Orchestrator] -->|poll claimable jobs| pg
    orch -->|spawn subprocess| ext[Extraction worker]
    orch -->|spawn subprocess| cls[Classification worker]
    ext -->|tokens, checkpoint, next job| pg
    cls -->|claim tokens, results, llm_calls, traces| pg
    ext --> nlp[Extractor port: spaCy / stub]
    cls --> llm[Classifier port: Claude / stub]
    evalcli[Evaluation CLI] --> pg
    evalcli --> reports[eval_reports/*.json]
```

Compose services: `postgres`, a one-shot `migrate-and-seed`, `api` (8080),
`orchestrator` (which spawns the stage workers).

**Flow**

1. `POST /process` — one transaction: upsert the document, create a run, create a
   pending extraction job. Returns 202.
2. The orchestrator polls for claimable jobs (pending, or running with an expired
   lease), respecting a per-stage concurrency limit, and spawns a worker.
3. The worker claims the job (sets lease owner and expiry, increments `attempts`)
   and heartbeats to extend the lease.
4. Extraction: split the text into parts, extract part by part, commit each part's
   tokens together with the job `checkpoint`. On the last part, in one transaction:
   mark the job succeeded, set `runs.total_tokens`, create the classification job.
5. Classification: loop over pending tokens of the run in batches at their current
   tier; commit after each batch. When no pending tokens remain, mark the job
   succeeded and the run completed.

**Contracts between components** are the database rows (job and token state) plus
these ports, all Pydantic-typed:

- `Extractor.extract(part: DocumentPart) -> list[ExtractedEntity]`
  (`text`, `nlp_entity_type`, `char_start`, `char_end`, `page_number`,
  `sentence_number`, `nlp_confidence`)
- `Classifier.classify(request: ClassificationRequest) -> ClassificationResponse`
  (request: tokens with context, prompt, model; response: per token
  `classification`, `confidence`, `reasoning`, plus usage and latency)
- `Splitter.split(text) -> list[DocumentPart]`
- `TraceStore`, repositories per aggregate, `Clock`.

Each port has a stub and a real implementation. Stub and real share one contract
test suite.

## 6. Data model

Ten tables.

```mermaid
erDiagram
    documents ||--o{ runs : has
    documents }o--|| runs : current_run
    runs ||--o{ jobs : has
    runs ||--o{ tokens : has
    jobs ||--o{ llm_calls : makes
    llm_calls ||--|| llm_traces : has
    llm_calls ||--o{ tokens : labelled
    prompts ||--o{ escalation_tiers : used_by
    prompts ||--o{ llm_calls : used_by
```

**Processing**

| Table | Fields |
|---|---|
| `documents` | `id` (client-supplied, e.g. `doc-123`), `current_run_id`, `created_at` |
| `runs` | `id`, `document_id`, `run_number`, `source_text`, `text_sha256`, `size_bytes`, `status`, `total_tokens`, `processed_count`, `failed_count`, `ruleset_version`, `ladder_version`, `created_at`, `completed_at` |
| `jobs` | `id`, `run_id`, `stage` (extraction, classification), `status`, `attempts`, `checkpoint`, `lease_owner`, `lease_expires_at`, `created_at`, `started_at`, `ended_at`, `last_error`; unique `(run_id, stage)` |
| `tokens` | `id`, `run_id`, `text`, `nlp_entity_type`, `char_start`, `char_end`, `page_number`, `sentence_number`, `nlp_confidence` (high, low, review), `status`, `tier`, `classification`, `confidence`, `reasoning`, `llm_call_id`, `classified_at`; unique `(run_id, char_start, char_end)` |

**LLM records**

| Table | Fields |
|---|---|
| `llm_calls` | `id`, `job_id`, `tier`, `provider`, `model`, `prompt_id`, `input_tokens`, `output_tokens`, `latency_ms`, `outcome` (ok, timeout, rate_limited, invalid_output, error), `error`, `created_at` |
| `llm_traces` | `llm_call_id`, `request` (full input, JSON), `response` (full output, JSON) |

**Team-editable, seeded from JSON files in the repo**

| Table | Fields |
|---|---|
| `prompts` | `id`, `name`, `kind` (classification, judge), `version`, `template`, `status` (draft, active, retired), `created_by`, `created_at`; unique `(name, version)` |
| `entity_ruler_patterns` | `id`, `ruleset_version`, `label`, `pattern` (spaCy pattern JSON), `confidence` (high, low, review), `status`, `created_by`, `created_at` |
| `escalation_tiers` | `id`, `ladder_version`, `level`, `model`, `prompt_id`, `context_scope` (sentence, paragraph, section), `accept_threshold`, `batch_size`, `status` |
| `golden_set` | `id`, `dataset`, `target_stage`, `text`, `expected` (JSON), `created_by`, `created_at` |

Notes:

- Statuses **(call)**: run `pending, extracting, classifying, completed, failed,
  superseded`; job `pending, running, succeeded, failed, cancelled`; token
  `pending, classified, needs_review, failed`.
- Categories: all eighteen spaCy default entity labels, plus the assignment's
  business categories. The full list is `PERSON, COMPANY, ADDRESS, DATE, NORP,
  FAC, GPE, LOC, PRODUCT, EVENT, WORK_OF_ART, LAW, LANGUAGE, TIME, PERCENT,
  MONEY, QUANTITY, ORDINAL, CARDINAL, UNKNOWN`. spaCy's `ORG` is named `COMPANY`
  as a category, to match the assignment's example **(call)**; `ADDRESS` and
  `UNKNOWN` have no spaCy equivalent. `nlp_entity_type` always holds the raw
  spaCy label. Stored as a string enum so adding one needs no schema migration.
- Token context (sentence, paragraph, section) is cut from `runs.source_text` by
  offset at classification time; it is not stored on the token.
- Seeding is idempotent. Versions are immutable; an edit creates a new draft.
- A run pins the `ruleset_version` and `ladder_version` it started with, so runs
  are reproducible and comparable.

**How the model answers the assignment**

- *Query by classification, document, page*: documents resolve to
  `current_run_id`; indexes on `tokens(run_id, classification)`,
  `tokens(run_id, page_number)`, and a partial index on pending tokens.
- *Progress*: `processed_count` (tokens in a final status) is incremented in the
  same transaction as the token write, so it cannot drift. The status endpoint
  shows `processed_count / total_tokens`.
- *Concurrent updates*: exactly one worker owns a run's stage at a time (jobs are
  unique on `(run_id, stage)`, claimed with `FOR UPDATE SKIP LOCKED`, owned by a
  lease). Every write is guarded by "this job is still running and I hold its
  lease", so a stale worker cannot write. Different documents never share rows.
  Tokens need no per-row claiming. **(call)**
- *Scaling classification* therefore means more classification jobs at once
  (more documents in parallel), independent of the extraction limit. Splitting
  one very large document across several classification workers is paper-only
  future work (a shard column on `jobs`). **(call)**

## 7. Extraction, confidence bands and sizing

- Extraction is spaCy's statistical model plus an entity ruler loaded from the
  active `entity_ruler_patterns`. spaCy's model gives no trustworthy per-entity
  score, so the band comes from how the entity was found:

| Band | When | Next |
|---|---|---|
| `high` | A ruler pattern with `confidence = high` matched | Labelled by rule at tier 0, no LLM call |
| `low` | Only the statistical model found it | LLM, starting at tier 1 |
| `review` | Ruler and model disagree, or the matching pattern says `review` | LLM, starting at tier 2 (paragraph context) |

- A rule's own `confidence` column lets a researcher mark a pattern as certain or
  as ambiguous ("contextual").
- "Disagree" **(call)**: the statistical model and the ruler are run separately
  and merged. If their spans overlap and the labels differ, the band is `review`
  and the ruler's span is the one stored. Same label on overlapping spans keeps
  the ruler's span and the ruler's band.
- spaCy has no address type, and the assignment's own example expects
  "123 Main St" to be classified `ADDRESS`. The seeded ruleset must include
  street-address patterns (label `ADDRESS`, band `review` so the LLM confirms
  with context), and the small test document must contain the assignment's
  example sentence so that it works end to end. An entity neither spaCy nor the
  ruler finds never reaches the LLM, so ruler coverage of the business
  categories is part of the extraction golden set.
- **Every number in a document is extracted and classified.** Numbers are
  usually important and their meaning depends on context (an amount, a
  quantity, a year, an identifier). The seeded ruleset has a catch-all pattern
  for any number-like token (digits, decimals, thousands separators, spelled-out
  numbers) labelled `CARDINAL` with band `low`, so a number spaCy misses still
  becomes a token and goes to the LLM with its sentence. Only unambiguous forms
  are `high` and skip the LLM: a currency symbol with an amount (`MONEY`) and a
  number followed by a percent sign (`PERCENT`). A more specific pattern or
  spaCy label wins over the catch-all when they overlap with the same span.
- Every spaCy default entity type becomes a token; nothing is dropped at
  extraction. The set of extracted types is an environment setting, defaulting
  to all eighteen. **(call)** on making it configurable.
- Sizing, all environment settings, starting values **(call)**:
  - `POST /process` body limit 10 MB; above it, HTTP 413.
  - Parts of at most 100,000 characters, cut on page or paragraph boundaries,
    never mid-sentence. Each part carries its base offset, so `char_start` and
    `char_end` are positions in the whole document.
  - LLM batches per tier (`batch_size`), context sentence capped at 500 characters.
- Pages: a form feed character starts a new page; otherwise the document is page 1.
  **(call)**
- Production path for very large documents (paper only): client uploads to blob
  storage and `POST /process` carries a reference.

## 8. Classification and escalation

Seeded ladder (editable in `escalation_tiers`):

| Tier | Model | Context |
|---|---|---|
| 0 | None (rule mapping from NLP type to category) | None |
| 1 | Small | Sentence |
| 2 | Small | Paragraph |
| 3 | Large | Paragraph plus surrounding section |

- A token's `tier` is the tier it will be tried at next (or was finally labelled
  at). After a call, if confidence is at or above the tier's `accept_threshold`
  the token becomes `classified`; otherwise its `tier` goes up by one and it stays
  `pending`. Past the top tier it gets status `needs_review` and keeps the top
  tier's answer (category, confidence, reasoning) as the best guess for the
  reviewer. It is `UNKNOWN` only when no model answered (invalid output, refusal).
  Changed after the document judge showed that most top-tier answers below the
  threshold were right; see `docs/decisions-log.md`.
- The tier change is committed with the call, so a resumed worker continues at the
  right tier.
- LLM output is validated with Pydantic. Invalid output is retried once, then
  treated as below threshold.
- Timeouts and rate limits are retried with backoff (honouring retry-after). After
  the retry budget, the token is marked `failed` and counted in `failed_count`;
  the job continues.
- The LLM is real by default. Three classifiers sit behind one interface, chosen
  by `LLM_PROVIDER`: the Anthropic API with `ANTHROPIC_API_KEY` from the
  environment (default; Daniel supplies the key and sends it to the evaluators),
  the Claude Code CLI for a developer machine without a key (host only, not in
  the containers), and a deterministic stub with a configurable delay for tests.
  Models: small tiers `claude-haiku-5-5`, large tier and judge `claude-opus-5-5`
  **(call)**. All three write `llm_calls` and `llm_traces`.
- Detailed documents: `docs/design/`.
- The call row and its trace are committed as soon as the LLM responds, before the
  token results.

## 9. Rerun and recovery

**Source of truth:** Postgres only.

**Partial rerun (crash recovery)**

- A dead worker's lease expires; the orchestrator re-spawns the job.
- Extraction resumes from `jobs.checkpoint`. The unique key on
  `(run_id, char_start, char_end)` makes re-inserting a part harmless.
- Classification selects only `pending` tokens of the run. Finished tokens are
  never touched. A kill loses at most the batch in flight.

**Retry of failures in the same run** **(call)**

- A job that exhausts its attempt limit becomes `failed` and so does its run. A
  run whose jobs succeeded but has `failed` tokens ends `completed` with
  `failed_count > 0`.
- `POST /process` with the same text and no `force` means "make sure this
  document is processed": if the current run has a failed job or failed tokens,
  it resets those (and only those) to `pending` in the same run and returns it;
  if the run is in progress or cleanly completed, it returns it unchanged.
  Classified tokens are never touched.

**Full rerun**

- Triggered by `POST /process` with changed text (detected by `text_sha256`) or
  `"force": true`.
- One transaction: create the new run, repoint `documents.current_run_id`, mark
  the old run `superseded`, cancel its unfinished jobs, delete its tokens (and
  their calls and traces **(call)**). The old run row stays as history.
- A late worker from the old run cannot write: its job is cancelled, and every
  write checks the job status and lease.

**Failure scenarios**

| Scenario | Handling |
|---|---|
| Crash after the LLM answered, before persisting | The call and trace are on record; the tokens are still `pending` and are re-classified on resume. The token update is conditional on `status = pending`, so a duplicate is harmless |
| Extraction crashes mid-way | Committed parts stay; the checkpoint and the unique key make the retry fill gaps without duplicates. Classification does not start until the extraction job succeeds |
| Database unavailable | Workers and orchestrator retry connections with backoff; the API returns 503. Nothing is acknowledged that was not committed; leases expire and work is re-claimed |

## 10. Durations

- `jobs.created_at`: job enqueued. `started_at`: first claimed by a worker (set
  once, not overwritten on resume). `ended_at`: job reached a final status.
- Stage duration = `ended_at - started_at` of that stage's job. Queue wait =
  `started_at - created_at`.
- Known consequence: there is no attempts table, so after a crash the duration
  includes the downtime before the resume. `attempts` shows that it happened.

## 11. API

| Endpoint | Purpose |
|---|---|
| `POST /process` | Body `{document_id, text, force?}`. 202 with `document_id`, `run_id`, `run_number`, `status` |
| `GET /documents/{id}/status` | Run status, `processed_count`, `total_tokens`, `failed_count`, the four stage timestamps, both durations, `attempts` |
| `GET /documents/{id}/tokens` | Filters: `classification`, `page`, `status`, `nlp_confidence`, `nlp_entity_type`; paginated |
| `GET /tokens` | Same filters across documents **(call)** |
| `GET /tokens/{id}/trace` | The LLM calls and full traces behind a token **(call)** |
| `POST /admin/prompts`, `/admin/entity-ruler-patterns`, `/admin/escalation-tiers`, `/admin/golden-set` | Create draft versions **(call)** |
| `POST /admin/evaluations` | Evaluate a draft and activate it if it passes; returns the report **(call)** |
| `GET /health` | Liveness and database reachability **(call)** |

There is no plain "activate" endpoint. A draft goes live only through
evaluate-and-activate (section 12), available as this endpoint and as a CLI
command running the same code, so a researcher needs neither a deploy nor a
developer.

## 12. Evaluation process

Vocabulary: "evaluation" means scoring quality against the golden set. The spaCy
rules are "entity ruler patterns", never "evaluators".

1. **Golden set** (table, seeded from JSON). Extraction cases: text and the
   expected entities with offsets and types. Classification cases: a token with
   context and the expected category.
2. **Deterministic scorers** (code). Extraction: precision, recall and F1 per
   type. Classification: accuracy, per-category precision and recall, confusion
   matrix. Band check: precision of `high` tokens, which skip the LLM and so must
   be near-perfect. Operations: escalation rate per tier, valid-output rate, token
   usage, latency.
3. **LLM judge.** For what has no exact answer: does the `reasoning` support the
   label given the context. The judge prompt lives in `prompts` (`kind = judge`),
   uses the large model, and returns a Pydantic verdict (pass or fail, score,
   rationale). The judge is itself checked: its agreement with the golden labels
   is reported, and it is not trusted below a set agreement.
4. **Thresholds** live in a JSON file in the repo, so changing the bar is a
   reviewed code change.
5. **Report.** Each evaluation writes one JSON file to `eval_reports/` (a mounted
   volume): candidate versions, dataset, metrics per scorer, judge results, cost,
   failing cases with full inputs and outputs, pass or fail with reasons. One
   baseline report is committed.
6. **Gate.** The evaluation command scores a draft (prompt, ruleset or ladder),
   compares against the thresholds and the baseline, and activates the draft only
   if it passes. There is no separate activate action.
7. Evaluation LLM calls are recorded in the report, not in `llm_calls`, to keep
   production tables free of evaluation data. **(call)**

Gate rules **(call)**:

- A **ruleset** draft is gated on the extraction scorers. spaCy is real and
  deterministic, so this works with no key and is the gate shown in the no-key
  demo.
- A **prompt** or **ladder** draft can only be activated by an evaluation run
  against a real model. With the stub the command still runs and writes a report
  (used by the test suite), but refuses to activate.
- If the judge is below its agreement bar, its verdicts are reported but do not
  count; the deterministic scorers still gate, and the report flags it.
- **Version unit:** a ruleset or ladder version is the whole set. Creating a
  draft copies the active set and applies the posted additions, changes and
  removals; all rows of a version share one status.
- **Seeds are bootstrap only.** On an empty table the seed is inserted as the
  active version. Afterwards a seed file with a higher version is inserted as a
  draft and must pass the gate like any other edit, so the repo cannot bypass
  the database.
- **Golden set** edits take effect immediately and are not gated (it is the
  ruler, not the thing measured). Every report records the golden set's size and
  a fingerprint, and the gate fails if the set shrank against the baseline.

Future work (paper only): sampling production tokens for the judge.

## 13. Local setup, tests and demo

- `docker compose up` starts everything; `.env.example` documents every setting.
- Test documents in the repo: small (5–10 entities), medium (20–50), large (100+).
- Tests: unit; integration against a real Postgres; scenario tests for all six
  demos, including `SIGKILL` of the classification subprocess and resume;
  concurrency tests; shared contract tests for stub and real adapters; property
  tests for the splitter (offsets survive splitting); architecture tests.
- Demo: one script or make target per scenario.
- Written deliverables for the assignment are in scope of the build plan:
  `README.md` and an architecture document covering Parts 1 and 2, with Mermaid
  diagrams, the technology table, schemas, contracts and trade-offs. They are
  separate files from this spec.
- `docs/ai-prompts.md` already holds the design conversation's prompts verbatim;
  the builder appends every later prompt.

## 14. Left to the builder

- Library choices not named here (web framework, database driver, migration tool,
  test and lint tooling, package manager).
- Package and module layout, within the constraints in section 3.
- Lease length, heartbeat interval, poll interval, retry budgets, per-stage
  concurrency limits, and threshold values (all configurable).
- Exact JSON shapes of seeds, `golden_set.expected`, traces and reports.
- The stub classifier's rules and the seeded patterns and prompts.
