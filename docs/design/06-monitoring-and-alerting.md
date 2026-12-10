# Monitoring and alerting

Because all state is in Postgres, almost every metric is a query over `runs`,
`jobs`, `tokens` and `llm_calls`. No extra instrumentation is needed to know what
the pipeline is doing.

## What is built and what is on paper

| Piece | Status |
|---|---|
| Structured JSON logs with `document_id`, `run_id`, `job_id`, `stage` on every line | Built |
| One log file per process (`api.log`, `orchestrator.log`, `worker.log` in `LOG_DIR`), same JSON as stdout | Built |
| `scripts/analyse_logs.py` / `make logs-check`: counts, criticals, stage timings; exits 1 on a critical line | Built |
| `GET /ops/metrics`: the metrics below as JSON, computed from the database | Built (call) |
| `GET /health`: liveness and database reachability | Built |
| `GET /tokens/{id}/trace`: full LLM input and output for one token | Built |
| Document judge score per document and flow total, tagged with the commit (`eval_reports/<time>-<commit>-e2e-*.json`) | Built (evaluation runs; see 10) |
| Dashboards, alert routing, on-call paging | Paper |

"Built" means planned for the POC build. All threshold values below are starting
points to be tuned once real numbers exist; none are measured.

## Measuring points

```mermaid
flowchart LR
    A[API] -->|M1 request rate, errors, latency| Q1[Extraction queue]
    Q1 -->|M2 depth, oldest wait| E[Extraction]
    E -->|M3 duration, chars/s, tokens per doc, band mix| Q2[Classification queue]
    Q2 -->|M4 depth, oldest wait| K[Classification]
    K -->|M5 duration, tokens/s, tier mix, escalation rate| L[LLM]
    L -->|M6 latency, error and rate-limit rate, tokens in/out, cost| K
    K -->|M7 failed and needs_review rate| D[(Results)]
    P[(Postgres)] -.->|M8 connections, slow queries| A
    O[Orchestrator] -.->|M9 expired leases, re-claims, attempts| Q1
```

## Metrics by stage

| Stage | Metric | Source | Bottleneck it reveals |
|---|---|---|---|
| API | Request rate, 4xx and 5xx rate, p95 latency | Access logs | API is the limit, or clients are sending bad input |
| API | 413 count | Access logs | Clients need the large-document path |
| Extraction queue | Pending extraction jobs; age of the oldest | `jobs` | Not enough extraction workers |
| Extraction | Duration per document; characters per second | `jobs`, `runs.size_bytes` | spaCy or pattern count is slow |
| Extraction | Tokens per document; share of `high`, `low`, `review` | `tokens` | Too few `high` means the ruler is weak and LLM cost will rise |
| Classification queue | Pending classification jobs; age of the oldest | `jobs` | Not enough classification workers |
| Classification | Duration per document; tokens per second | `jobs`, `tokens` | LLM latency or rate limits |
| Classification | Share of tokens finishing at each tier; escalation rate | `tokens.tier` | Cheap tier is not good enough, or thresholds are too strict |
| LLM | p50 and p95 latency per model | `llm_calls` | Provider slowness |
| LLM | Outcome mix: ok, timeout, rate_limited, invalid_output, refused | `llm_calls` | Rate limits, or a prompt that produces bad output |
| LLM | Input and output tokens, and cost, per document and per tier | `llm_calls` | Cost drift |
| Quality | `failed` rate; `needs_review` rate | `tokens` | Model or prompt regression |
| Recovery | Jobs with `attempts > 1`; expired leases per hour; failed jobs | `jobs` | Workers are crashing |
| Database | Connections in use, slow queries, table growth of `llm_traces` | Postgres statistics | Database is the limit; traces need retention |
| Configuration | Active versions; time since last activation; last evaluation result | Config tables, `eval_reports/` | A change correlates with a metric shift |
| Correctness | Document judge score per document, documents correct (score at `JUDGE_CORRECT_FROM` or above), flow total score | End-to-end reports, one per commit | A commit made extraction or labels worse |
| Judge | Judge latency, input and output tokens per document; failed judge calls; gap to the annotations | End-to-end reports | The judge is slow, costly or no longer agrees with people |

## Alerts

| Alert | Starting threshold | Likely cause | First action |
|---|---|---|---|
| Extraction backlog | Oldest pending extraction job older than 2 minutes | Too few extraction workers | Raise the extraction limit |
| Classification backlog | Oldest pending classification job older than 5 minutes | Too few workers or provider rate limits | Check rate-limit rate; raise the limit if the provider has room |
| Stuck job | A `running` job with an expired lease not re-claimed within 2 poll intervals | Orchestrator is down | Restart the orchestrator |
| Crash loop | Any job reaching the attempt limit | Bad input or a bug | Read `last_error`; look at the trace |
| LLM error rate | More than 5% of calls not `ok` over 10 minutes | Provider incident or bad key | Check outcome mix; `auth` errors page immediately |
| LLM rate limited | More than 10% `rate_limited` over 10 minutes | Concurrency above quota | Lower the classification limit or batch more |
| LLM latency | p95 more than twice the weekly baseline | Provider slowness | Nothing to fix locally; watch the backlog alert |
| Invalid output | More than 2% `invalid_output` over 1 hour | Prompt or model change | Compare prompt versions in `llm_calls` |
| Escalation surge | Share of tokens reaching the top tier doubles against baseline | Ruler regression, threshold change, or new document type | Check recent activations |
| Review surge | `needs_review` rate above 5% of tokens over 1 hour | Same as above | Sample traces |
| Cost per document | Above twice the weekly baseline | Escalation surge or bigger documents | Check tier mix and `size_bytes` |
| Failed tokens | Any run completing with `failed_count > 0` | Retries exhausted | Retry the run |
| Database | Connection pool above 80%, or `/health` failing | Too many workers or slow queries | Reduce concurrency; check slow queries |
| Critical log line | 1 critical line or more in any process's log (`make logs-check`) | A failed job, an outage, a lost or rejected request | Read the line's event and ids in `criticals.csv` |
| Documents correct | Fewer than 90% of documents at `JUDGE_CORRECT_FROM` or above | A rule, prompt or code change | Read the judge's findings of the documents that fell |
| Correctness drop | Flow total below `JUDGE_CORRECT_FROM`, or any document correct at the previous commit now below it | A rule, prompt or code change | Read the judge's findings for that document; follow the loop in 10 |
| Judge drift | Mean gap between judge score and annotation above 0.05 | The judge prompt or model changed, or the annotations are wrong | Read the disagreeing findings against the document |
| Trace growth | `llm_traces` size above its budget | No retention | Apply retention |

## Log events and the critical level

Every stage logs ids, counts, durations and outcomes, never document or token text:
`request accepted`, `request replayed`, `extraction started` / `finished` (tokens, ms),
`classification started`, `classification batch` (tier, model, tokens, calls, ms,
classified / escalated / review / failed), `classification finished`, `llm retry`
(warning: outcome, try, wait), `job finished`, `worker spawned`.

`critical` is kept for what a person must act on, so that "any critical line" can be
the alert: `job failed` (attempts used up, LLM authentication), `llm retries used up`,
`database unavailable` (API and orchestrator), `request file not written`,
`request replay rejected`, `request replay failed`, `settings invalid`. Files are
not rotated in the process (`WatchedFileHandler`); rotate with logrotate.

## Reading a bottleneck

Three numbers locate almost any slowdown:

1. **Queue wait** per stage: `jobs.started_at - jobs.created_at`. High means not
   enough workers for that stage.
2. **Stage duration**: `jobs.ended_at - jobs.started_at`. High with a low queue
   wait means the stage itself is slow.
3. **LLM share of classification time**: sum of `llm_calls.latency_ms` for the job
   against the stage duration. High means the provider is the limit; low means
   the worker or database is.

## Tracing a single result

Every token links to the call that labelled it, and every call to its full trace,
its prompt version, its model and its job. From any wrong label a person can reach
the exact prompt, context and response in one request to
`GET /tokens/{id}/trace`.
