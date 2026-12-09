# Design documents

Status: design only. Nothing is implemented yet; "built" in these documents means
planned for the proof-of-concept build.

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

The agreed design these expand on:
`../superpowers/specs/2026-12-09-document-pipeline-design.md`.

## Not written yet

| Document | Why it is needed |
|---|---|
| Evaluation process | Golden set, scorers, judge, gate; currently only in the spec |
| Test strategy | How the 70/30 ratio, scenario tests and guard checks are met |
| Deployment and scaling view | Local Compose against the production mapping |
| README and demo script | Required by the assignment; written with the build |
