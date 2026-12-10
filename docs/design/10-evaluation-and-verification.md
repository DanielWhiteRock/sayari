# Evaluation and verification

How we know the pipeline is right, how a change is allowed in, and how quality is followed
from one commit to the next.

Three checks work at three different scales:

| Check | What it looks at | When it runs | Decides |
|---|---|---|---|
| Evaluation gate | Golden cases: extraction spans and single-token labels | Before a rule set, prompt or ladder version is activated | Whether the draft goes live |
| Token judge (`LlmJudge`) | One label with its context and the reasoning given | Inside the gate, on a fixed sample | Whether the reasoning supports the label; its agreement is a gate threshold |
| Document judge (`LlmDocumentJudge`) | A whole processed document and every final token | After a document finishes processing, in `scripts/e2e_eval.py` | The document's score, whether it is correct (score at the threshold or above, 0.9 by default), and the flow's total score |

The gate and the token judge are described in the spec and in "Changing rules and
prompts safely" in the root README. This document adds the document judge, the
verification loop it drives, and quality monitoring per commit.

## The document judge

The other scorers check what someone annotated. The document judge reads the document
itself, so it also sees an entity that was never extracted and a document nobody has
annotated.

| | |
|---|---|
| Input | The whole document text and every final token (index, start, text, category), inside `<document_data>` tags with `<` escaped |
| Prompt | `seeds/document_judge_v1.md`: the same categories and rules as the classifier and the annotation guidelines, and "report only mistakes, only when confident" |
| Model | `claude-opus-5-5` by default (`--judge-model`). It is stronger than the classification tiers, so it can catch their mistakes |
| Output | JSON schema: `wrong` (token index, problem, right category, reason) and `missed` (text, category, reason) |
| Problems | `wrong_category`, `not_an_entity`, `wrong_span`, `is_an_entity` (a token rejected as `NOT_ENTITY` that is an entity); and missed entities |
| Kept per call | Score, correctness, counts, every finding, latency, input tokens, output tokens |

The judge returns only its findings; the score is computed from them, in code:

| Finding | Counts as |
|---|---|
| A token with no finding | correct |
| `wrong_category` | one extra and one missed: the label given is wrong, and the right one is absent |
| `not_an_entity`, `wrong_span` | one extra; for a wrong span, the right entity is also listed under `missed` |
| `is_an_entity` on a rejected token | one missed |
| A missed entity | one missed |
| A token correctly rejected as `NOT_ENTITY` | nothing, so correct rejections do not inflate the score |

**score = 2·correct / (2·correct + extra + missed)**. This is the same strict F1 the
annotation scorer uses, so the two numbers can be compared directly. A document with
nothing to find and nothing found scores 1.0. A document is **correct when its score is
at least the threshold**: `JUDGE_CORRECT_FROM`, 0.9 by default, read from the environment
or `.env` (`JudgeSettings`). `--correct-from` overrides it for one run. It must be above 0
and at most 1, and every report records the threshold it used.

The **flow total** adds up every document's correct, extra and missed counts and applies
the same formula: one micro-averaged score for the whole run. The run also counts how many
documents were judged, how many were correct, and how many judge calls failed.

What a judge call costs is expected and recorded. Its input is roughly the document's
size plus the token list plus the prompt, about 5,000 tokens for a 1 KB document. Its
output grows with the number of mistakes, not with document size.

A judge call that fails (timeout, invalid output) is recorded as `judge failed` with
whatever usage it had. It is never scored as correct.

## Can the judge be trusted: calibration

The golden and held-out documents also have human annotations. For them the report puts
the judge's score next to the annotation-based strict F1 and records:

- the mean and largest gap between the two scores;
- correctness agreement: how often both put the document on the same side of the threshold.

When the judge and the annotation disagree, the finding is read against the document
before anything is changed. Either the annotation was wrong, and it is corrected under the
annotation guidelines, or the judge was wrong, and that is a note on the judge prompt.

## The verification loop

```mermaid
flowchart TD
    C[Commit] --> R[e2e_eval.py: documents through POST /process]
    R --> J[Document judge on every completed document]
    J --> S[Score per document and flow total, tagged with the commit]
    S --> Q{Every document and the flow total<br/>at the threshold or above?}
    Q -->|yes| D[Report published; done]
    Q -->|no| F[Read each finding against the document]
    F --> W{Is the finding real?}
    W -->|judge wrong| P[Note against the judge prompt; calibration records it]
    W -->|real mistake| RC[Find the stage that caused it:<br/>extraction rule, span cleanup, prompt, ladder]
    RC --> T[Write a failing test for the general case]
    T --> X[Fix; make check; evaluation gate for rule and prompt changes]
    X --> H[Held-out extraction must not drop]
    H --> C
```

The rules of the loop:

1. **Root cause, not the document.** A fix is a general rule with a unit test, never a
   special case for one document, the same as the held-out process in the root README.
2. **Test first.** The failing test is written before the fix.
3. **Nothing goes live ungated.** Rule set and prompt changes still go through the
   evaluation gate. Code changes must pass `make check`, which includes the held-out
   extraction floors.
4. **Rerun what changed.** Documents under the threshold are run again on the new commit, and the
   new report replaces the old one as that set's current result.

## Monitoring per commit

Every end-to-end report is tagged with the commit it ran on:

- the file name is `eval_reports/<UTC time>-<commit>-e2e-<prefix>.json`;
- the report records `commit`. It ends in `-dirty` when tracked files had uncommitted
  changes, which marks a result that cannot be reproduced from the history.

So quality is a series over commits, and a change can be traced to the commit that caused
it.

| Signal | From | Watch for |
|---|---|---|
| Flow total score | `judge.total.score` | Below the threshold, or lower than the previous commit |
| Documents correct | `judge.total.documents_correct` / `documents_judged` | Any document dropping below the threshold that was correct at the previous commit |
| Judge cost | `judge.total.input_tokens`, `output_tokens`, `latency_ms_total`, `latency_ms_max` | Input per document far above its expected size: the token list or prompt has grown |
| Judge failures | `judge.total.documents_failed` | Above zero: a timeout or a schema problem in the judge |
| Calibration | `judge.calibration` | Mean gap above 0.05, or agreement below 0.9: the judge or the annotations need a look |
| Pipeline cost and speed | `llm_calls`, stage durations, per document (see 06) | Model tokens or classification time per document rising between commits |

The dashboard report (built from these files and the database) shows each document's
score and correctness with its judge latency and tokens, the judge's findings, and the
flow total, each with the commit it came from.

In production, the same judge could run on a small, fixed sample of real documents per
deploy, with the same tagging. That would track quality on live traffic, where no
annotations exist. It is on paper only: in this POC the judge runs in evaluation, and
production runs are not judged.
