# ERD and indexing

Ten tables in one Postgres database. Postgres is the only source of truth for
processing state.

## Entity relationship diagram

```mermaid
erDiagram
    documents ||--o{ runs : "has"
    runs ||--o{ jobs : "has"
    runs ||--o{ tokens : "has"
    jobs ||--o{ llm_calls : "makes"
    llm_calls ||--|| llm_traces : "has"
    llm_calls ||--o{ tokens : "labelled"
    prompts ||--o{ llm_calls : "rendered for"
    prompts ||--o{ escalation_tiers : "used by"

    documents {
        text id PK "client-supplied, e.g. doc-123"
        uuid current_run_id FK "the run queries read"
        timestamptz created_at
    }
    runs {
        uuid id PK
        text document_id FK
        int run_number "1, 2, 3 per document"
        text source_text
        text text_sha256 "detects changed text"
        bigint size_bytes
        text status "pending, extracting, classifying, completed, failed, superseded"
        int total_tokens "set when extraction ends"
        int processed_count "tokens in a final status"
        int failed_count
        int ruleset_version "pinned at start"
        int ladder_version "pinned at start"
        timestamptz created_at
        timestamptz completed_at
    }
    jobs {
        uuid id PK
        uuid run_id FK
        text stage "extraction, classification"
        text status "pending, running, succeeded, failed, cancelled"
        int attempts
        int checkpoint "extraction: last committed char offset"
        text lease_owner
        timestamptz lease_expires_at
        timestamptz created_at "enqueued"
        timestamptz started_at "first claim, set once"
        timestamptz ended_at "final status reached"
        text last_error
    }
    tokens {
        uuid id PK
        uuid run_id FK
        text text
        text nlp_entity_type "raw spaCy label"
        int char_start
        int char_end
        int page_number
        int sentence_number
        text nlp_confidence "high, low, review"
        text status "pending, classified, needs_review, failed"
        int tier "next tier to try, or tier that labelled it"
        text classification
        real confidence
        text reasoning
        uuid llm_call_id FK "null for tier 0"
        timestamptz classified_at
    }
    llm_calls {
        uuid id PK
        uuid job_id FK
        int tier
        text provider "anthropic, claude_cli, stub"
        text model
        uuid prompt_id FK
        int input_tokens
        int output_tokens
        int latency_ms
        text outcome "ok, timeout, rate_limited, invalid_output, refused, error"
        text error
        timestamptz created_at
    }
    llm_traces {
        uuid llm_call_id PK
        jsonb request "full input"
        jsonb response "full output"
    }
    prompts {
        uuid id PK
        text name
        text kind "classification, judge"
        int version
        text template
        text status "draft, active, retired"
        text created_by
        timestamptz created_at
    }
    entity_ruler_patterns {
        uuid id PK
        int ruleset_version
        text label
        jsonb pattern "spaCy pattern"
        text confidence "high, low, review"
        text status "draft, active, retired"
        text created_by
        timestamptz created_at
    }
    escalation_tiers {
        uuid id PK
        int ladder_version
        int level "0..3"
        text model "null for tier 0"
        uuid prompt_id FK
        text context_scope "none, sentence, paragraph, section"
        real accept_threshold
        int batch_size
        text status "draft, active, retired"
    }
    golden_set {
        uuid id PK
        text dataset
        text target_stage "extraction, classification"
        text text
        jsonb expected
        text created_by
        timestamptz created_at
    }
```

`documents.current_run_id` also points at `runs`; it is left out of the lines above
to keep the diagram readable. `entity_ruler_patterns`, `escalation_tiers` and
`golden_set` are reference data: runs pin a version number, not a foreign key.

## Constraints

| Table | Constraint | Why |
|---|---|---|
| `runs` | unique `(document_id, run_number)` | Run numbers are ordered per document |
| `jobs` | unique `(run_id, stage)` | Exactly one job, so exactly one worker, per stage of a run |
| `tokens` | unique `(run_id, char_start, char_end)` | Re-running extraction after a crash cannot duplicate tokens |
| `tokens` | check `char_end > char_start` | Offsets are sane |
| `prompts` | unique `(name, version)` | Versions are immutable |
| `prompts` | partial unique `(name) where status = 'active'` | At most one active version per prompt |
| `escalation_tiers` | unique `(ladder_version, level)` | One row per tier per ladder |
| all status and enum columns | check constraint on allowed values | A typo cannot reach the table |
| `documents.current_run_id` | deferrable foreign key | Document and first run are created in one transaction |

"One active ruleset" and "one active ladder" are enforced inside the activation
transaction, because the status is repeated on every row of a version.

## Indexes

| Index | Serves |
|---|---|
| `jobs (status, lease_expires_at) where status in ('pending','running')` | Orchestrator poll: claimable jobs and expired leases |
| `runs (document_id)` | Run history of a document |
| `tokens (run_id, classification)` | `GET /documents/{id}/tokens?classification=` |
| `tokens (run_id, page_number)` | Query tokens by page |
| `tokens (run_id, tier) where status = 'pending'` | Classification worker picks the next batch; stays small as tokens finish |
| `tokens (classification)` | Cross-document `GET /tokens?classification=` |
| `tokens (llm_call_id)` | Trace lookup for a token; cleanup on full rerun |
| `llm_calls (job_id, created_at)` | Cost and latency per job; trace listing |
| `llm_calls (prompt_id)` | Compare prompt versions |
| `entity_ruler_patterns (ruleset_version)` | Load a ruleset at job start |
| `golden_set (dataset, target_stage)` | Load cases for an evaluation |

Primary keys and unique constraints already provide the remaining lookups.

## How the model answers the assignment

- **Query by classification, document or page.** A document resolves to its
  `current_run_id`; the three token indexes cover the filters. A superseded
  run's tokens are deleted, so every token row is current.
- **Progress.** `processed_count` is incremented in the same transaction as the
  token write, so "150 of 500" never drifts from the rows.
- **Concurrent updates without conflicts.** One leased job per run and stage means
  one writer per run and stage. Different documents never share rows. Every write
  checks that the job is still running and the lease is still held.

## Cleanup on full rerun

One transaction: mark the old run `superseded`, cancel its unfinished jobs, delete
its `tokens`, `llm_calls` and `llm_traces`. The old `runs` and `jobs` rows stay as
a history of durations.
