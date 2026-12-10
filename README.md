# Document processing pipeline

A proof of concept that takes a text document, extracts every entity and every number
from it with an NLP model plus rules, classifies each one with an LLM, stores one row per
token in PostgreSQL, and serves the result over HTTP while reporting progress.

- Design: [`docs/design/`](docs/design/README.md) (ERD, data flow, workflow, error handling,
  security, monitoring, interfaces, trade-offs) and the agreed spec in
  [`docs/superpowers/specs/`](docs/superpowers/specs/2026-12-09-document-pipeline-design.md).
- Prompts used with the AI agent while building this: [`docs/ai-prompts.md`](docs/ai-prompts.md).

## Run it

Requirements: Docker with Compose. Nothing else is needed on the host.

```sh
cp .env.example .env        # runs on the stub classifier; for Claude set LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY
make up                     # postgres, migrate + seed, api on :8080, orchestrator
make demo                   # the six demo scenarios, one after another
make down                   # stop and delete the data volume
```

Open <http://localhost:8080/ui/> for the browser view: submit a document, watch progress,
see the text with every token highlighted by classification, filter, open a token to see
the LLM trace behind its label, and rerun.

### The API

```sh
curl -X POST http://localhost:8080/process -H 'content-type: application/json' \
  -d '{"document_id": "doc-123", "text": "Dana Levi paid $1,250.00 to Acme Corp on 2026-06-30."}'
curl http://localhost:8080/documents/doc-123/status
curl 'http://localhost:8080/documents/doc-123/tokens?classification=PERSON'
```

| Route | What it does |
|---|---|
| `POST /process` | Submit a document. Same id and same text: nothing is redone. Same id and new text: a new run replaces the old one, also while the old one is still being processed. `"force": true` reruns unchanged text. |
| `GET /documents/{id}/status` | State, `processed_count` / `total_tokens`, per-stage timestamps and durations, the run's configuration versions. |
| `GET /documents/{id}/tokens` | The tokens of the current run. Filters: `classification`, `status`, `page` (page number in the document); paging: `limit`, `offset`. |
| `GET /documents` | Documents with their progress. |
| `GET /documents/{id}/text` | The stored text (used by the UI to highlight tokens). |
| `GET /tokens` | Tokens across documents, same filters. |
| `GET /tokens/{id}/trace` | Every LLM call behind a token: prompt version, model, answer, confidence, reasoning, duration. |
| `GET /ops/metrics` | Queue depth and age per stage, retries and failures, tokens by status, tier and confidence band, LLM latency percentiles and token use per model. |
| `GET /health` | Liveness. |
| `/admin/*` | Configuration drafts, evaluation and activation. Needs the `X-Admin-Token` header. |
| `DELETE /admin/request-files` | Delete the saved request files of finished runs (`status=completed`, `failed` or `superseded`). |
| `GET /ui/` | The browser view. |

`GET /openapi.json` has the full schema.

### Request files and logs

Every accepted request is first saved as `REQUESTS_DIR/<request_id>.json`, then queued;
if the API stops in between, it replays the file on its next start (a file it cannot
read moves to `rejected/`). Each process writes JSON lines to `LOG_DIR/<process>.log`
(`api`, `orchestrator`, `worker`) as well as stdout. In Compose both are volumes:

```sh
make logs-pull     # copy the stack's logs to ./logs
make logs          # summary, plus CSVs in logs/analysis
make logs-check    # exit 1 if any line is critical
```

### Which LLM

The classifier is an interface with three adapters, chosen by `LLM_PROVIDER`:

| Value | Use |
|---|---|
| `anthropic` | The Anthropic API through the official SDK. Needs `ANTHROPIC_API_KEY`. Covered by unit and contract tests against the SDK's types, and run against the live API on 10 December 2026: the four live contract tests pass (`RUN_LIVE_LLM=1`), and a 12-token document ran through the Compose stack in 7.0 s of classification, 3 calls (Haiku at tiers 1–2, Opus at tier 3), all `ok`. |
| `claude_cli` | The local `claude` command, run without tools and with a JSON schema for the answer. Used for the evaluations in this repository, on the host. |
| `stub` | A deterministic classifier for tests and for running without any key. The default. |

## How it works

1. `POST /process` stores the document and a run, and queues an extraction job. PostgreSQL
   is both the store and the queue: a worker owns a job only through an atomic claim
   (`UPDATE ... WHERE` the job is free or its lease expired), kept alive by heartbeats.
2. The orchestrator claims jobs and starts one worker process per job. A worker that dies
   loses its lease and the job is taken again; nothing is processed twice because tokens
   belong to a run and writes are idempotent.
3. Extraction: the spaCy model's entities are tidied (bare entity, no article or title; a
   range is two entities), merged with rule patterns that carry a confidence band, and
   completed with every number, with names found only in part, and with capitalised
   phrases the model did not recognise.
4. Classification: a ladder of tiers. A token a high-confidence rule is certain of gets
   its category without an LLM call; the rest go to the LLM in batches with their context.
   The LLM answers with one of 19 categories, `UNKNOWN` (an entity it cannot place, kept
   for review) or `NOT_ENTITY` (the candidate should not have been extracted). A token
   even the top tier is unsure about is flagged `needs_review`. It keeps that tier's
   answer as the best guess, so a reviewer confirms a label instead of starting from
   nothing. The `status` field tells a client which labels are confirmed.
5. Progress is `processed_count / total_tokens`; each stage records when it started and
   finished.
   A token the LLM could not answer after the retry budget is marked `failed` and still
   counted as processed, so a run can end `completed` with `failed_count > 0`; posting the
   same text again retries only those tokens.

Layers are enforced by import-linter: `domain` ← `application` and `infrastructure` ←
`entrypoints`. All data crossing a boundary is a Pydantic model.

## Changing rules and prompts safely

Rules (`seeds/entity_ruler_patterns.json`), prompts (`seeds/prompts.json`) and the tier
ladder are versioned configuration in the database. A new version is a draft until it
passes the evaluation gate:

```sh
python -m docpipe.entrypoints.evaluate --kind ruleset --version 11 --activate
python -m docpipe.entrypoints.evaluate --kind prompt --version classify_v1:5 --activate
```

The gate scores the draft on the golden set (`seeds/golden_set.json`,
`seeds/golden_documents.json`) and activates it only if every threshold in
`seeds/eval_thresholds.json` holds: extraction F1, classification accuracy, precision of
the high-confidence band, an LLM judge's agreement, and no shrinking of the golden set
against the saved baseline. Reports are written to `eval_reports/`.

### Document judge (end-to-end runs)

`scripts/e2e_eval.py` sends documents through `POST /process`. Once a document has been
processed, one strong-model call (`--judge-model`, default `claude-opus-5-5`, prompt
`seeds/document_judge_v1.md`) reads the whole text and every final token, and lists only
the mistakes it finds:

- a wrong category;
- a token that is not an entity;
- a wrong span;
- a rejected token that is really an entity;
- an entity that was never extracted.

The score is the strict F1 computed from those mistakes, so every lost point points at a
finding. A wrong label counts once as extra and once as missed. A document is **correct**
when its score is at least `JUDGE_CORRECT_FROM`, 0.9 by default. Set it in the environment
or `.env`; `--correct-from` overrides it for one run. `JUDGE_MODEL` sets the judge's model.

The report, `eval_reports/<time>-<commit>-e2e-<prefix>.json`, records the following:

- for each document: the score, correctness, findings, and the judge's latency, input
  tokens and output tokens;
- for the whole flow: the total score;
- calibration: how far the judge's score is from the annotation-based strict F1;
- the git commit the run was made on. The commit ends in `-dirty` if tracked files had
  changed.

`--no-judge` skips the judge step.

## Reports

- [Pipeline dashboard](https://claude.ai/artifact/T8x7TnPwns1agpCCuqUvrh): judge scores per
  document and for the whole flow (commit b310b94), model tokens and time per document,
  entities per document, the judge's findings, the log analysis, and the alerts below.
- [Requirements coverage](https://claude.ai/artifact/LUEEiJTiRpfpRH9M791xbu): every
  requirement of the assignment and where it is met.

### Alerts

An alert is on, and its dashboard card red, when its value crosses its threshold:

| Alert | Threshold | Checked by |
|---|---|---|
| Critical log lines | 1 line or more | `make logs-check` (exit 1), dashboard |
| Flow score (document judge) | below 0.90 (`JUDGE_CORRECT_FROM`) | `scripts/e2e_eval.py`, dashboard |
| Documents correct | below 90% of documents | dashboard |

The critical alert is on in the published run: it is the deliberately truncated request
file of the replay demo, moved to `rejected/`, left there as an example.

## Quality evidence

| What | Where | Result |
|---|---|---|
| Extraction on the golden set (rules only, no LLM) | `make check`, `tests/quality/test_live_seeds.py` | F1 0.980, high-band precision 1.000 |
| Classification on the golden set (real model) | `eval_reports/prompt-classify_v1-5-claude-cli.json` | accuracy 0.985, judge agreement 0.983 |
| The 13 golden documents through `POST /process` (real model) | `eval_reports/e2e-golden-claude-cli.json` | span F1 0.984, label accuracy 0.992 |
| 30 held-out web documents through `POST /process` (real model) | `data/heldout/first_pass.jsonl`, `after_fix.jsonl`, `eval_reports/e2e-heldout-claude-cli.json` | first pass: span F1 0.880, labels 0.961; final: 0.957, 0.991 |
| Extraction on the held-out documents (no LLM) | `tests/quality/test_heldout_extraction.py` | recall 0.958, F1 0.923 |

### The held-out documents: checking for overfitting

The golden set is what rules and prompts are gated on, so it cannot also show that they
generalise. Thirty other documents were downloaded from the web (encyclopedia, news,
travel, fiction, science abstracts, government notices, technical text; list in
`data/heldout/sources.json`) and annotated blind by annotators that never saw the
pipeline's output.

They were processed in order. Each document's first result was recorded before anything
was changed for it (`data/heldout/first_pass.jsonl`, append-only). Its errors were then
analysed, and what they taught was added as a general rule with a unit test, never as a
special case for that document, and only if the golden gate still passed. Where a
held-out annotation contradicted the golden set's convention, the golden set won and the
difference was left as an error.

First-pass span F1, on documents the pipeline had never seen:

| Documents | Span F1 | Label accuracy |
|---|---|---|
| 1 to 10 | 0.858 | 0.972 |
| 11 to 20 | 0.863 | 0.920 |
| 21 to 30 | 0.928 | 0.990 |

The later documents score higher on first sight than the early ones: the rules learned
from earlier documents carry over. After the loop, all thirty were run again with the
final configuration: span F1 0.957, label accuracy 0.991 (784 expected entities, 33
missed, 34 unexpected). What remains is mostly annotator convention ("early 1900s",
"2022 FIFA World Cup" as one event) and long names the small model splits.

## Tests

```sh
make check     # ruff, mypy --strict, import-linter, file-size and test-ratio limits, pytest
```

- `tests/unit` — domain, application use cases on in-memory fakes, NLP post-processing,
  LLM adapters with fake transports, scorers and the gate.
- `tests/integration` — the repositories, queue and API against a real PostgreSQL
  (testcontainers).
- `tests/scenarios` — the assignment's scenarios with real worker processes: happy path,
  progress, rerun while processing, full rerun, concurrent documents, worker crash.
- `tests/contract` — every extractor and classifier adapter obeys the same contract.
- `tests/architecture` — the layering.
- `tests/quality` — the live seeds meet the bar; the held-out documents still extract.

Guard rails for whoever changes the code next, human or agent: no file over 400 lines,
strict typing, layering enforced, rules validated before they are stored, configuration
activated only through the gate, behaviour tests pinned to a frozen copy of the seeds
(`tests/fixtures/seeds`) so that tuning the live seeds cannot silently change what the
tests mean.

## Layout

```
src/docpipe/domain            types, enums, ports
src/docpipe/application       use cases, the tier ladder, evaluation
src/docpipe/infrastructure    PostgreSQL, spaCy, LLM adapters, seed loading
src/docpipe/entrypoints       API, UI, orchestrator, worker, seed and evaluate commands
seeds/                        rules, prompts, ladder, golden set, thresholds
data/documents                the three demo documents (small, medium, large)
data/golden, data/heldout     annotated documents and the held-out logs
scripts/demo                  the six demo scenarios
```

## Limits of this proof of concept

- English only, with the small spaCy model. A larger model would raise recall on rare
  names; the rule and candidate layers were built to make up for it.
- One orchestrator. The queue design allows several; this was not exercised under load.
- Text in, tokens out. PDF and other formats are a parsing step in front of `/process`.
- Document text is stored in plain form in PostgreSQL; see `docs/design/05-security.md`
  for what a production deployment adds.
