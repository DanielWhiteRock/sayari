# Technology selection and trade-offs

Answers Parts 1.1 and 2.1 of the assignment.

## Technology selection

| Component | Options considered | Choice | Justification |
|---|---|---|---|
| Inter-component communication | Message broker (RabbitMQ, Kafka, Redis streams); workflow engine (Temporal); direct HTTP calls between stages; database as queue | **Postgres as the queue**: job rows claimed with `FOR UPDATE SKIP LOCKED` and a lease | State and queue are the same rows, so they cannot disagree. Resuming after a crash is restarting a worker. No outbox, no second system to run or explain |
| Data storage | Document store (MongoDB); key-value (Redis, DynamoDB); blob storage plus an index; relational SQL | **Postgres** | Needs are relational: filter tokens by document, classification and page; count progress; transactional state changes across run, job and token. Unique keys give idempotent writes; row locks give safe concurrency |
| Local development | Cloud emulators (LocalStack); in-memory fakes only; containers | **Docker Compose** with real Postgres; stub LLM for tests; real LLM by key or by CLI | One command starts the same components that run in production. Tests hit a real database, so locking and transaction behaviour are actually tested |
| Language and typing | — | Python 3.12, Pydantic v2, mypy strict | Required language; typed boundaries everywhere |
| API | Flask, Django, FastAPI | FastAPI | Request and response models are the Pydantic types already used in the domain |
| Extraction | Regex only; NLTK; a transformer NER model; spaCy | spaCy small English model plus entity ruler | The ruler is a rules layer non-developers can extend with JSON patterns; the small model keeps the image light. Gives up accuracy against a transformer model |
| Classification | Rules only; one fixed model; tiered models | Rules, then Claude Haiku 5.5, then Claude Opus 5.5 | Most tokens are cheap to label; cost is spent only where confidence is low |
| Stage execution | Threads in one process; long-running worker services; one process per unit of work | One subprocess per stage of a document (a Kubernetes Job in production) | A crash is isolated to one document's stage; the same command runs locally and in production; stages have separate concurrency limits |
| Configuration | Code and environment only; a config service; database tables | Versioned rows in Postgres, seeded from JSON | Researchers and product can change rules and prompts without a deploy, behind an evaluation gate |
| LLM traces | External trace service (Langfuse, Phoenix); log files; database | Postgres (`llm_calls`, `llm_traces`) | One place to debug, joined to the token, with no extra containers |

## Trade-off analysis

| Decision | Alternatives considered | Why this approach | What we give up |
|---|---|---|---|
| Postgres as the queue | A broker; a workflow engine | Single source of truth; no dual-write problem; simplest recovery story | Broker-level throughput and fan-out. Polling adds latency of up to one poll interval. At very high job rates the jobs table becomes a hot spot. The queue sits behind an interface so a broker can replace it |
| Unit of work is one stage of one document | One message per token; one unit for the whole document | One writer per run and stage removes token-level contention and makes progress and recovery simple. Per-document units would not let stages scale separately | One very large document is classified by a single worker; it cannot be spread across workers without the sharding described as future work |
| Subprocess per job | In-process threads or async tasks; always-on worker services | Kill-safe isolation; the API stays up when a worker dies; maps one-to-one to a pod | Process start-up cost per job (loading the spaCy model each time). Poor fit for a flood of tiny documents, where a long-running worker would be better |
| Lease and heartbeat for ownership | Trust the child's exit code; Postgres advisory locks | Works the same for subprocesses and pods, and survives an orchestrator crash | Recovery waits for the lease to expire, so a crash costs up to one lease length of delay |
| A run per processing attempt; full rerun creates a new run and deletes the old run's tokens | Overwrite rows in place; keep every run's tokens as versions | The switch is atomic, and stale tokens cannot be seen. Late writes from the old run are rejected by the guard | Previous results are not kept, so two runs cannot be compared token by token. Only durations and counts survive |
| Commit per batch | Commit per token; commit once per document | Bounded loss on a crash with far fewer transactions than per token | A crash repeats up to one batch of LLM calls |
| Stored progress counter | Count token rows on every status request | Constant-time status reads; updated in the token's own transaction, so it cannot drift | One extra row update per batch on the run row |
| Durations on the job row, no attempts table | An attempts table with a row per try | One row per stage answers "extraction took 5s, classification took 45s" directly | After a crash the duration includes the downtime; only `attempts` shows it happened |
| Confidence band from how the entity was found | A numeric score from the model | spaCy's NER does not expose a calibrated per-entity score; the source is honest and explainable | Coarse: three bands, no fine ranking within a band |
| Escalation ladder | Always use the large model; always use the small one | Spends on context and model size only when needed | More moving parts. Depends on the model's self-reported confidence, which is poorly calibrated, so thresholds must be tuned on the golden set |
| Rules decide `high` tokens with no LLM call | Send every token to the LLM | Large cost saving on obvious entities | A wrong `high` rule produces a wrong label with no second opinion. The gate checks high-band precision for this reason |
| Extract every spaCy entity type | Only the types the business names | Nothing is lost at extraction | Many low-value tokens (numbers, ordinals) and more LLM calls unless ruler patterns cover them |
| Configuration in the database with an evaluation gate | Configuration in code, changed by deploy | The team can iterate without developers | The gate is only as good as the golden set. Production behaviour can change with no code change, so versions are pinned on every run and call |
| Context derived from offsets | Store sentence and paragraph on each token | Smaller token rows; one copy of the text | Recomputed on every classification; depends on the source text staying with the run |
| Source text stored in Postgres | Blob storage with a reference | Fewer components; fine up to the 10 MB limit | Not suitable for very large documents; the blob path is described but not built |
| Traces in Postgres | An external trace tool | No extra infrastructure; joins to tokens | No trace UI; the table grows fast and needs retention |
| Real spaCy and a real LLM | Mocks, which the assignment allows | Demonstrates prompting, error handling and cost control, which are graded when the LLM is real | The evaluator needs a key or the stub; runs cost money and are not deterministic |
| Progress by polling the status endpoint | Server-sent events or websockets | Trivial to use with `curl`, which is how the assignment shows it | Not push; updates are as fresh as the poll |

## Decisions that would change first at scale

1. Queue: move job notification to a broker once job rates make polling the limit.
2. Text storage: move source text to blob storage once documents exceed the limit.
3. Sharding: split classification of one document across workers.
4. Traces: move to a dedicated store with retention.
