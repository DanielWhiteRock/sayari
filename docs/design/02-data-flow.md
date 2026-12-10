# Data flow

How a document's text becomes classified tokens, and where each piece of data
lives.

## Document data

```mermaid
flowchart TD
    A[Client: document_id + text] --> B[API: validate, size check, sha256]
    B -->|runs.source_text, size_bytes| DB[(Postgres)]
    DB --> C[Splitter: parts up to 100,000 chars, cut on page or paragraph]
    C --> D[spaCy statistical model]
    C --> E[Entity ruler from active entity_ruler_patterns]
    D --> F[Merge and assign confidence band]
    E --> F
    F -->|tokens: text, type, offsets, page, sentence, band| DB
    DB --> G{Tier router}
    G -->|band high: tier 0| H[Rule mapping: NLP type to category]
    G -->|band low: tier 1| I[Context builder: sentence]
    G -->|band review: tier 2| J[Context builder: paragraph]
    I --> K[Render prompt from active prompts row]
    J --> K
    K --> L[LLM adapter]
    L -->|llm_calls + llm_traces, committed first| DB
    L --> M[Validate output with Pydantic]
    M -->|confidence at or above threshold| N[Token classified]
    M -->|below threshold| O[tier + 1, stays pending]
    O --> G
    O -->|past top tier| P[needs_review with the top tier's best answer]
    H --> N
    N -->|classification, confidence, reasoning, processed_count + 1| DB
    P --> DB
    DB --> Q[API: status, tokens, trace]
```

Notes:

- The LLM never receives the whole document. It receives a batch of tokens, each
  with its context cut from `runs.source_text` by offset.
- Context is not stored on the token. Sentence, paragraph and section are derived
  from the offsets each time.
- Tier 3 feeds the paragraph plus the surrounding section to the large model.

## Configuration data

```mermaid
flowchart LR
    S[JSON seed files in the repo] -->|first boot: active; later: draft| C[(prompts, entity_ruler_patterns, escalation_tiers, golden_set)]
    R[Researcher or product: POST /admin/...] -->|new draft version| C
    C --> E[Evaluate-and-activate]
    G[(golden_set)] --> E
    T[Thresholds JSON in the repo] --> E
    E -->|report| F[eval_reports/*.json]
    E -->|only if passed| C
    C -->|active version read at job start| W[Workers]
```

A run records the `ruleset_version` and `ladder_version` it started with, and each
LLM call records its `prompt_id`. Any result can be traced back to the exact
configuration that produced it.

## Where each piece of data lives

| Data | Stored in | Written by | Read by |
|---|---|---|---|
| Source text, hash, size | `runs` | API | Extraction worker, context builder |
| Processing state and progress | `runs`, `jobs` | API, workers | Orchestrator, status endpoint |
| Extracted entities | `tokens` | Extraction worker | Classification worker, API |
| Classification result | `tokens` | Classification worker | API |
| Model, prompt, usage, latency | `llm_calls` | Classification worker | Trace endpoint, ops metrics |
| Full LLM input and output | `llm_traces` | Classification worker | Trace endpoint |
| Rules, prompts, ladder, golden set | Their four tables | Seed, admin API, evaluation gate | Workers, evaluation |
| Evaluation results | `eval_reports/*.json` | Evaluation command | People, the gate's baseline check |
| Structured logs | stdout (JSON) | All services | Log collector |

## Data that leaves the system

Only the LLM adapter sends data out: token text and its context go to the model
provider. Nothing else leaves the database. See `05-security.md`.
