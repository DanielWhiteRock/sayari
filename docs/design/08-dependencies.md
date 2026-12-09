# Dependencies

What the system needs to run, to be developed, and how its own modules may depend
on each other. Library picks are the agent's calls; exact versions are pinned in
the lockfile at build time, not listed here.

## Runtime

| Dependency | Used for | Why this one |
|---|---|---|
| Python 3.12 | Everything | Required language; modern typing |
| Postgres 16 | State, queue, configuration, traces | One source of truth; row locks with skip-locked give a safe queue |
| FastAPI + Uvicorn | HTTP API | Pydantic-native request and response models |
| Pydantic v2 + pydantic-settings | Domain types, validation, environment config | Type-safe boundaries; required by the brief |
| SQLAlchemy 2 (typed) + psycopg 3 | Database access | Typed queries, explicit transactions |
| Alembic | Schema migrations | Versioned, repeatable schema |
| spaCy + `en_core_web_sm` | Extraction and the entity ruler | The rules layer the team extends is a spaCy feature; small model keeps the image light |
| `anthropic` SDK | Real LLM classifier and judge | Official SDK; structured output and typed errors |
| structlog | JSON logs with run and job ids | Correlation without custom code |

## Development and checks

| Dependency | Used for |
|---|---|
| uv | Environment and lockfile |
| pytest, pytest-cov | Tests and the coverage floor |
| testcontainers (Postgres) | Integration tests against a real database |
| hypothesis | Property tests (splitter offsets, idempotent writes) |
| httpx | API tests |
| mypy (strict) | Type safety gate |
| ruff | Lint and format |
| import-linter | Enforces the layer rules below |
| A small script | 400-line file limit and the test-to-code ratio |
| pip-audit | Known-vulnerability check |

## Infrastructure and external services

| Dependency | Needed for | Required? |
|---|---|---|
| Docker and Docker Compose | Running everything locally | Yes |
| Anthropic API key (`ANTHROPIC_API_KEY`) | Real classification in the containers | Yes for the default setup |
| Claude Code CLI, logged in | Real classification on a developer machine without a key | Optional |
| Network access to the LLM provider | Real classification | Yes unless `LLM_PROVIDER=stub` |

With `LLM_PROVIDER=stub` the whole system, tests and demos run with no key and no
network.

## Environment settings

| Setting | Purpose |
|---|---|
| `DATABASE_URL` | Postgres connection |
| `LLM_PROVIDER` | `anthropic`, `claude_cli` or `stub` |
| `ANTHROPIC_API_KEY` | Key for the Anthropic adapter |
| `ADMIN_API_TOKEN` | Required on `/admin/*` |
| `MAX_BODY_BYTES` | Request limit (10 MB) |
| `PART_MAX_CHARS` | Splitter part size (100,000) |
| `CONTEXT_MAX_CHARS` | Cap on a context sentence (500) |
| `EXTRACTION_CONCURRENCY`, `CLASSIFICATION_CONCURRENCY` | Per-stage worker limits |
| `LEASE_SECONDS`, `HEARTBEAT_SECONDS`, `POLL_SECONDS` | Recovery timing |
| `JOB_MAX_ATTEMPTS`, `LLM_RETRY_BUDGET` | Failure limits |
| `STUB_DELAY_MS` | Artificial delay for the stub classifier (kill demo) |
| `EXTRACTED_TYPES` | NLP types that become tokens (default: all) |

## Internal module dependencies

```mermaid
flowchart TD
    EP[entrypoints: api, orchestrator, worker, seed, evaluate] --> APP[application: use cases]
    EP --> INF[infrastructure: postgres, spacy, anthropic, cli, stub]
    APP --> DOM[domain: types, enums, ports]
    INF --> DOM
```

Rules, enforced by import-linter so a violation fails the check:

- `domain` imports nothing from the project and no framework except Pydantic.
- `application` imports `domain` only. It sees ports, never implementations.
- `infrastructure` imports `domain` only. Adapters do not import each other.
- `entrypoints` is the only layer that wires implementations to ports.
- Nothing imports `entrypoints`.

This is what makes the system open for extension: a new extractor, classifier,
scorer or store is a new file in `infrastructure` plus one line of wiring, with
no change to `application` or `domain`.

## Service startup order

```mermaid
flowchart LR
    PG[postgres healthy] --> MS[migrate, then seed: one-shot]
    MS --> API[api :8080]
    MS --> ORC[orchestrator]
```

## Not depended on, on purpose

| Left out | Reason |
|---|---|
| Message broker (RabbitMQ, Kafka, Redis) | Would be a second source of truth; Postgres does the job at this scale |
| Workflow engine (Temporal) | Heavy locally and hides the recovery reasoning |
| Task framework (Celery) | Needs a broker; its retry model would duplicate ours |
| LLM framework (LangChain and similar) | One call with a typed schema does not need one |
| External trace service (Langfuse, Phoenix) | Traces are in Postgres; no extra containers |
