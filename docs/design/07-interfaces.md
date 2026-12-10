# Interfaces

The contracts between components: domain types, ports, the HTTP API and the
worker command. Signatures are the design; bodies are for the build.

All types are Pydantic models or string enums. Ports are `typing.Protocol`
classes, so an implementation can be swapped without touching its callers.

## Domain types

```python
class NlpConfidence(StrEnum):
    HIGH = "high"; LOW = "low"; REVIEW = "review"

class Category(StrEnum):
    PERSON = "PERSON"; COMPANY = "COMPANY"; ADDRESS = "ADDRESS"; DATE = "DATE"
    NORP = "NORP"; FAC = "FAC"; GPE = "GPE"; LOC = "LOC"; PRODUCT = "PRODUCT"
    EVENT = "EVENT"; WORK_OF_ART = "WORK_OF_ART"; LAW = "LAW"
    LANGUAGE = "LANGUAGE"; TIME = "TIME"; PERCENT = "PERCENT"; MONEY = "MONEY"
    QUANTITY = "QUANTITY"; ORDINAL = "ORDINAL"; CARDINAL = "CARDINAL"
    UNKNOWN = "UNKNOWN"

class ContextScope(StrEnum):
    NONE = "none"; SENTENCE = "sentence"; PARAGRAPH = "paragraph"; SECTION = "section"

class DocumentPart(BaseModel):
    text: str
    base_offset: int          # position of this part in the whole document
    first_page: int
    first_sentence: int

class ExtractedEntity(BaseModel):
    text: str
    nlp_entity_type: str      # raw spaCy label
    char_start: int           # position in the whole document
    char_end: int
    page_number: int
    sentence_number: int
    nlp_confidence: NlpConfidence

class TokenToClassify(BaseModel):
    token_id: UUID
    text: str
    nlp_entity_type: str
    context: str              # sentence, paragraph or section

class ClassificationRequest(BaseModel):
    model: str
    prompt_template: str
    tokens: list[TokenToClassify]

class TokenClassification(BaseModel):
    token_id: UUID
    classification: Category
    confidence: float         # 0.0 to 1.0
    reasoning: str

class LlmUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    latency_ms: int

class ClassificationResponse(BaseModel):
    results: list[TokenClassification]
    usage: LlmUsage
    raw_request: dict[str, object]    # stored in llm_traces
    raw_response: dict[str, object]
```

## Stored records

Typed definitions of the document manifest and the token, matching the tables in
`01-erd-and-indexing.md`.

```python
class Stage(StrEnum):
    EXTRACTION = "extraction"; CLASSIFICATION = "classification"

class RunStatus(StrEnum):
    PENDING = "pending"; EXTRACTING = "extracting"; CLASSIFYING = "classifying"
    COMPLETED = "completed"; FAILED = "failed"; SUPERSEDED = "superseded"

class JobStatus(StrEnum):
    PENDING = "pending"; RUNNING = "running"; SUCCEEDED = "succeeded"
    FAILED = "failed"; CANCELLED = "cancelled"

class TokenStatus(StrEnum):
    PENDING = "pending"; CLASSIFIED = "classified"
    NEEDS_REVIEW = "needs_review"; FAILED = "failed"

class DocumentRecord(BaseModel):
    id: str
    current_run_id: UUID
    created_at: datetime

class RunRecord(BaseModel):              # the document manifest
    id: UUID
    document_id: str
    run_number: int
    text_sha256: str
    size_bytes: int
    status: RunStatus
    total_tokens: int | None             # None until extraction ends
    processed_count: int
    failed_count: int
    ruleset_version: int
    ladder_version: int
    created_at: datetime
    completed_at: datetime | None

class JobRecord(BaseModel):              # stage state and timestamps
    id: UUID
    run_id: UUID
    stage: Stage
    status: JobStatus
    attempts: int
    checkpoint: int | None               # extraction only
    lease_owner: str | None
    lease_expires_at: datetime | None
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    last_error: str | None

class TokenRecord(BaseModel):
    id: UUID
    run_id: UUID
    text: str
    nlp_entity_type: str
    char_start: int
    char_end: int
    page_number: int
    sentence_number: int
    nlp_confidence: NlpConfidence
    status: TokenStatus
    tier: int
    classification: Category | None
    confidence: float | None
    reasoning: str | None
    llm_call_id: UUID | None
    classified_at: datetime | None

class LlmCallRecord(BaseModel):
    id: UUID
    job_id: UUID
    tier: int
    provider: str
    model: str
    prompt_id: UUID
    input_tokens: int
    output_tokens: int
    latency_ms: int
    outcome: str
    error: str | None
    created_at: datetime
```

`RunRecord` leaves out `source_text` so that status and listing queries never
load the document body; the text is read separately by the workers.

## Ports

```python
class Splitter(Protocol):
    def split(self, text: str) -> list[DocumentPart]: ...

class Extractor(Protocol):
    def extract(self, part: DocumentPart) -> list[ExtractedEntity]: ...

class Classifier(Protocol):
    def classify(self, request: ClassificationRequest) -> ClassificationResponse: ...

class ContextBuilder(Protocol):
    def build(self, source_text: str, char_start: int, char_end: int,
              scope: ContextScope) -> str: ...

class Scorer(Protocol):
    name: str
    def score(self, cases: list[GoldenCase], outputs: list[CaseOutput]) -> ScoreResult: ...

class Judge(Protocol):
    def judge(self, token: TokenToClassify, result: TokenClassification) -> JudgeVerdict: ...

class DocumentJudge(Protocol):  # implemented by LlmDocumentJudge; used by scripts/e2e_eval.py
    def judge(self, text: str, tokens: Sequence[FinalToken]) -> DocumentJudgement: ...

class TraceStore(Protocol):
    def save(self, call: LlmCallRecord, request: dict[str, object],
             response: dict[str, object]) -> UUID: ...

class Clock(Protocol):
    def now(self) -> datetime: ...
```

Repositories (one per aggregate: runs, jobs, tokens, configuration) are also
ports. Their methods name the state transitions in `03-workflow-and-events.md`,
for example `JobRepository.claim(job_id, owner, lease_seconds)` and
`TokenRepository.save_results(job_id, owner, results)`.

Errors a `Classifier` may raise are typed, so the worker's handling does not
depend on the provider: `LlmTimeout`, `LlmRateLimited(retry_after)`,
`LlmUnavailable`, `LlmAuthError`, `LlmRefused`, `LlmInvalidOutput`.

## Implementations

| Port | Implementations |
|---|---|
| `Extractor` | `SpacyExtractor` (statistical model + entity ruler from the database); `StubExtractor` (tests) |
| `Classifier` | `AnthropicClassifier` (API key); `ClaudeCliClassifier` (developer machine, no key); `StubClassifier` (tests, deterministic, configurable delay) |
| `Splitter` | `BoundarySplitter` (page, then paragraph, never mid-sentence) |
| `Scorer` | Extraction F1, classification accuracy and per-category precision and recall, high-band precision, operations (cost, latency, escalation) |
| `Judge` | `LlmJudge` (prompt of kind `judge`, large model) |
| Document judge | `LlmDocumentJudge` (prompt `seeds/document_judge_v1.md`, large model, one call per document; score computed from its findings, see 10) |

The provider is chosen by `LLM_PROVIDER` (`anthropic`, `claude_cli`, `stub`).
Stub and real implementations pass the same contract tests.

### `AnthropicClassifier`

- Official `anthropic` Python SDK. Structured output through
  `client.messages.parse()` with a Pydantic output model, so the response is
  schema-valid before our own validation. Exact parameter names are taken from
  the SDK documentation at build time, not from memory.
- Models: `claude-haiku-5-5` for the small tiers, `claude-opus-5-5` for the large
  tier and the judge. Effort set low for classification.
- No sampling parameters and no forced tool choice: current models reject them.
- Usage (`input_tokens`, `output_tokens`) is read from the response; latency is
  measured around the call.
- The SDK's typed exceptions are mapped to the port's errors, most specific
  first. The SDK already retries transient failures; the worker's retry budget
  sits above that.
- `stop_reason` is checked before reading content; a refusal becomes `LlmRefused`.
- The stable part of the prompt comes first so prompt caching can apply when the
  prompt is long enough to qualify.

### `ClaudeCliClassifier`

- Runs the Claude Code CLI in non-interactive print mode with JSON output, as a
  subprocess with an argument list, the prompt on stdin and a timeout.
- Parses the JSON envelope for the result text, usage and duration, then
  validates the result text against the same Pydantic output model.
- Uses the developer's own CLI login. Works on the host only: it is not available
  inside the containers. Exact flags are confirmed against the installed CLI at
  build time.

## HTTP API

Port 8080. JSON in and out.

**`POST /process`**

```json
{"document_id": "doc-123", "text": "John Smith works at Acme Corp...", "force": false}
```

```json
{"document_id": "doc-123", "run_id": "6f1c...", "run_number": 1, "status": "pending"}
```

202 on accept. Same text and no `force`: returns the current run, retrying its
failures if any. Changed text or `force`: full rerun. 413 over 10 MB, 422 on
invalid input, 503 if the database is unreachable.

**`GET /documents/{id}/status`**

```json
{
  "document_id": "doc-123", "run_id": "6f1c...", "run_number": 1,
  "status": "classifying", "size_bytes": 5120,
  "processed_count": 150, "total_tokens": 500, "failed_count": 0,
  "extraction": {"status": "succeeded", "attempts": 1,
                 "started_at": "...", "ended_at": "...", "duration_seconds": 5.0},
  "classification": {"status": "running", "attempts": 2,
                     "started_at": "...", "ended_at": null, "duration_seconds": null}
}
```

**`GET /documents/{id}/tokens`** — filters `classification`, `page`, `status`,
`nlp_confidence`, `nlp_entity_type`; `limit`, `offset`.

```json
{
  "total": 12, "limit": 50, "offset": 0,
  "items": [{
    "id": "a41b...", "text": "John Smith", "nlp_entity_type": "PERSON",
    "char_start": 0, "char_end": 10, "page_number": 1, "sentence_number": 1,
    "nlp_confidence": "high", "status": "classified", "tier": 0,
    "classification": "PERSON", "confidence": 1.0,
    "reasoning": "Matched ruler pattern.", "classified_at": "..."
  }]
}
```

**Other endpoints**

| Endpoint | Purpose |
|---|---|
| `GET /tokens` | Same filters across documents |
| `GET /tokens/{id}/trace` | LLM calls and full traces behind a token |
| `POST /admin/prompts` | Create a draft prompt version |
| `POST /admin/entity-ruler-patterns` | Create a draft ruleset (copy of active plus changes) |
| `POST /admin/escalation-tiers` | Create a draft ladder |
| `POST /admin/golden-set` | Add or change golden cases |
| `POST /admin/evaluations` | Evaluate a draft; activate if it passes; returns the report |
| `GET /ops/metrics` | Operational metrics as JSON |
| `GET /health` | Liveness and database reachability |

`/admin/*` requires the admin token header. Errors use one shape:
`{"error": {"code": "...", "message": "..."}}`.

**`DELETE /admin/request-files?status=completed|failed|superseded`** (admin token)

Deletes the request files of runs with that status and marks their `requests` rows
`file_deleted_at`; any other status is a 422. Returns `{"status": "completed", "deleted": 3}`.

A `POST /process` whose body cannot be saved returns 503 `request_not_saved`; a body
that is not `application/json` returns 415 `unsupported_media_type`; blank text is a 422.

## Worker and command-line contracts

| Command | Meaning | Exit code |
|---|---|---|
| `worker extract --job-id <id>` | Run one extraction job | 0 done or nothing to do; non-zero on failure |
| `worker classify --job-id <id>` | Run one classification job | Same |
| `orchestrator` | Poll and spawn workers until stopped | — |
| `seed` | Load JSON seeds (idempotent) | 0 or non-zero on invalid seed |
| `evaluate --kind <prompt\|ruleset\|ladder> --version <n> [--activate]` | Score a draft, write a report, optionally activate | 0 passed; non-zero failed |
| `scripts/e2e_eval.py [--documents --annotations --prefix --judge-model --no-judge]` | Send documents through `POST /process`, score against annotations, run the document judge, write a report tagged with the commit | 0 if every document completed |

A worker told to run a job it cannot claim (already owned, cancelled or finished)
exits 0 without doing anything, so duplicate spawns are harmless.

## LLM output schema

The model is asked for exactly this, per batch:

```python
class ClassificationOutput(BaseModel):
    results: list[TokenClassification]
```

A response is rejected if a `token_id` is missing, unknown or repeated, if a
category is outside `Category`, or if a confidence is outside 0 to 1.
