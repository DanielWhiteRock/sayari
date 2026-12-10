# Design documents

Status: implemented as a proof of concept. These documents describe the design; the
root `README.md` describes how to run it and what was measured.

| Document | Covers | Diagrams |
|---|---|---|
| [01 ERD and indexing](01-erd-and-indexing.md) | Ten tables, constraints, indexes | ERD |
| [02 Data flow](02-data-flow.md) | Text to classified tokens; configuration flow | Two flowcharts |
| [03 Workflow and events](03-workflow-and-events.md) | Components, happy path, events, state machines | Sequence, three state diagrams |
| [04 Error handling and recovery](04-error-handling-and-recovery.md) | Error taxonomy, crash recovery, full rerun, the three failure scenarios | Flowchart, two sequences |
| [05 Security](05-security.md) | Trust boundaries, threats and controls, personal data | Trust boundary |
| [06 Monitoring and alerting](06-monitoring-and-alerting.md) | Metrics per stage, bottlenecks, alerts | Measuring points |
| [07 Interfaces](07-interfaces.md) | Domain types, ports, HTTP API, commands | — |
| [08 Dependencies](08-dependencies.md) | Runtime, development, settings, module layering | Layers, startup order |
| [09 Technology and trade-offs](09-technology-and-tradeoffs.md) | Technology selection table; alternatives, reasons and costs of each decision | — |
| [10 Evaluation and verification](10-evaluation-and-verification.md) | Gate, token judge, document judge and its score, the verification loop, quality per commit | Verification loop |

The agreed design these expand on:
`../superpowers/specs/2026-12-09-document-pipeline-design.md`.

## Covered elsewhere

| Topic | Where |
|---|---|
| Evaluation gate (golden set, scorers, token judge) | The spec, "Changing rules and prompts safely" in the root README, and 10 |
| Test strategy and guard checks | "Tests" in the root README, `Makefile` |
| Held-out documents and overfitting check | "Quality evidence" in the root README, `data/heldout/` |
| Running and demo | Root README, `scripts/demo/` |
