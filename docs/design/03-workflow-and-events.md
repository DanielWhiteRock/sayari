# Workflow and events

Components, what each is responsible for, and how work moves between them.

There is no message broker. An "event" here is a committed state change in
Postgres; the consumer finds it by querying. That keeps one source of truth and
makes every event durable and replayable by definition.

## Components

| Component | Responsibility | Scales by |
|---|---|---|
| API service | Accept documents, serve status, tokens, traces, admin drafts | More API replicas |
| Orchestrator | Find claimable jobs, spawn one worker per job, enforce per-stage limits | One per node locally; replaced by Kubernetes Jobs in production |
| Extraction worker | Split, extract, band, write tokens, enqueue classification | Extraction concurrency limit |
| Classification worker | Route tokens through tiers, call the LLM, write results | Classification concurrency limit |
| Evaluation command | Score a draft against the golden set, write a report, activate if passed | Runs on demand |
| End-to-end evaluation with the document judge | Process documents through the API, judge each one, report score, correctness and flow total per commit (see 10) | Runs on demand |
| Postgres | State, queue, configuration, traces | Vertical, then read replicas for queries |

Each worker is the same command locally and in production:
`worker extract --job-id <id>` or `worker classify --job-id <id>`.

## Happy path

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant P as Postgres
    participant O as Orchestrator
    participant E as Extraction worker
    participant K as Classification worker
    participant L as LLM

    C->>A: POST /process
    A->>P: tx: document, run, extraction job (pending)
    A-->>C: 202 run_id
    O->>P: poll claimable jobs
    O->>E: spawn worker extract
    E->>P: claim job (lease), started_at
    loop each part
        E->>P: tx: tokens + checkpoint
    end
    E->>P: tx: job succeeded, total_tokens, classification job (pending)
    O->>P: poll claimable jobs
    O->>K: spawn worker classify
    K->>P: claim job (lease), started_at
    K->>P: tier 0: label high tokens by rule
    loop each batch of pending tokens
        K->>L: classify batch
        L-->>K: labels, confidence, reasoning
        K->>P: tx: llm_call + trace
        K->>P: tx: token results, processed_count
    end
    K->>P: tx: job succeeded, run completed
    C->>A: GET /documents/{id}/status
    A->>P: read run + jobs
    A-->>C: processed_count / total_tokens, durations
```

Workers extend their lease with a heartbeat while they run.

## Events

| Event (committed state change) | Emitted by | Consumed by | Effect |
|---|---|---|---|
| Extraction job `pending` | API | Orchestrator | Spawns an extraction worker |
| Job `running` with a live lease | Worker | Orchestrator | Job is not claimable |
| Lease expired on a `running` job | Time | Orchestrator | Job is claimable again (crash recovery) |
| Extraction job `succeeded` + classification job `pending` | Extraction worker | Orchestrator | Spawns a classification worker |
| Token `pending` at tier N | Extraction or classification worker | Classification worker | Token is tried at tier N |
| Token reaches a final status | Classification worker | Status endpoint | `processed_count` moves |
| Classification job `succeeded` | Classification worker | Status endpoint | Run is `completed` |
| Run `superseded`, jobs `cancelled` | API (full rerun) | Old worker | Its next write is rejected and it exits |
| Draft version created | Admin API or seed | Evaluation command | Eligible for evaluate-and-activate |
| Version `active` | Evaluation command | Workers at next job start | New configuration applies |

## State machines

```mermaid
stateDiagram-v2
    direction LR
    state "Run" as R {
        [*] --> pending
        pending --> extracting
        extracting --> classifying
        classifying --> completed
        extracting --> failed
        classifying --> failed
        failed --> extracting: retry
        failed --> classifying: retry
        pending --> superseded
        extracting --> superseded
        classifying --> superseded
        completed --> superseded
        failed --> superseded
    }
```

```mermaid
stateDiagram-v2
    direction LR
    state "Job" as J {
        [*] --> pending
        pending --> running: claimed
        running --> running: lease expired, re-claimed
        running --> succeeded
        running --> failed: attempt limit reached
        failed --> pending: retry via POST /process
        pending --> cancelled: full rerun
        running --> cancelled: full rerun
    }
```

```mermaid
stateDiagram-v2
    direction LR
    state "Token" as T {
        [*] --> pending
        pending --> classified: accepted at a tier
        pending --> pending: below threshold, tier + 1
        pending --> needs_review: past top tier
        pending --> failed: retry budget spent
        failed --> pending: retry via POST /process
    }
```

## Three documents at once

The orchestrator spawns up to the per-stage limit. Each worker owns a different
run, so they share no rows and need no coordination beyond the job claim.

## Production mapping

| Local | Production |
|---|---|
| Orchestrator spawning subprocesses | Kubernetes Jobs created from pending job rows, or one Deployment per stage scaled on pending-job count |
| Per-stage concurrency setting | Replica counts or Job parallelism per stage |
| Compose Postgres | Managed Postgres |
