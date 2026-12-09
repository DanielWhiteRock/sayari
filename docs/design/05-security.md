# Security

Scope is a proof of concept that runs locally. This document says which controls
are built and which are described for production only. "Built" means planned for
the POC build, not yet implemented.

## Trust boundaries

```mermaid
flowchart LR
    subgraph untrusted [Untrusted]
        C[Client]
        D[Document text]
        M[LLM output]
    end
    subgraph semi [Trusted with limits]
        R[Researchers and product: admin API]
    end
    subgraph trusted [Trusted]
        A[API]
        W[Workers]
        P[(Postgres)]
    end
    X[LLM provider]
    C --> A
    D --> A
    R --> A
    A --> P
    W --> P
    W -->|token text + context| X
    X -->|M| W
```

## Threats and controls

| Threat | Control | Status |
|---|---|---|
| API key leaked | Key only in environment (`ANTHROPIC_API_KEY`); `.env` is git-ignored; `.env.example` has no values; the key is never logged or stored in traces | Built |
| Prompt injection from document text | Document text goes only in the user turn, inside delimiters, with an instruction that it is data. The model has no tools. Output is constrained to the category enum by structured output and re-validated by Pydantic. Worst case is a wrong label, which the escalation and evaluation process are built to catch | Built |
| Malicious or broken LLM output | Never executed, never interpolated into SQL; validated against a Pydantic model; unknown categories rejected | Built |
| SQL injection | Parameterised queries only; filters are typed enums, not strings | Built |
| Oversized or malformed input | 10 MB body limit, Pydantic request models, `document_id` restricted to a safe pattern and length | Built |
| Bad configuration from a non-developer | Drafts validated on write; versions immutable; activation only through the evaluation gate; `created_by` recorded | Built |
| Expensive or hostile ruler patterns | Pattern JSON validated against spaCy's schema on write; pattern count and regex length capped | Built |
| Unauthenticated admin changes | Static admin token from the environment required on `/admin/*` | Built (call) |
| Unauthenticated read or submit | None in the POC. Production: authentication at the gateway and per-tenant authorisation on `document_id` | Paper |
| Command injection through the CLI adapter | Subprocess called with an argument list, never a shell; prompt passed on stdin; fixed timeout | Built |
| Container breakout or lateral movement | Services run as a non-root user; Postgres port bound to localhost only; no secrets baked into images | Built |
| Over-privileged database access | POC uses one role. Production: separate roles (API read-mostly, workers write, migrations own the schema) | Paper |
| Vulnerable dependencies | Lockfile with pinned versions; dependency audit in the check command | Built |
| Denial of service by volume | Per-stage concurrency limits and the body limit. Production: rate limiting at the gateway and per-tenant quotas | Partly built |
| Spending attack through the LLM | Batch sizes, tier ladder and retry budgets bound the calls per document; cost per run is visible in `llm_calls` | Built |

## Personal data

Documents contain names, addresses and dates, which is personal data.

| Concern | Position |
|---|---|
| Data sent to a third party | Token text and context go to the LLM provider. Only the needed context is sent, never the whole document. Production needs a data-processing agreement and, where required, a zero-retention arrangement |
| Full text in traces | `llm_traces` holds complete inputs and outputs for debugging. Production: retention period with scheduled deletion, restricted access, optional redaction |
| Logs | Logs carry ids, counts and timings. Document text and token text are not logged |
| Deletion | Deleting a document removes its runs, tokens, calls and traces. A full rerun already deletes the previous run's tokens, calls and traces |
| Encryption | POC: none beyond the local machine. Production: TLS in transit, encryption at rest on the managed database |

## The two LLM adapters and their credentials

| Adapter | Credential | Where it can run |
|---|---|---|
| Anthropic API | `ANTHROPIC_API_KEY` in the environment | Anywhere, including the containers |
| Claude CLI | The developer's own logged-in CLI session | The developer's machine only; not inside the containers and not in production |

The CLI adapter exists so a developer can run real classifications without an
API key. It must not be the configured provider in any shared environment.

## Not covered

Multi-tenancy, single sign-on, audit log export, key rotation and network policy
are out of scope for the POC and would be designed with the platform they run on.
