# AI prompt log

Every prompt given to the AI agent (Claude Code) while designing and building this
project, verbatim and in order. Kept as the "AI proficiency" deliverable.

Agent: Claude Code. Process: requirements were discussed and a design document was
approved before any code was written (see `docs/superpowers/specs/`).

## 2026-12-09 — Design session

**1.**
> cool! im going through and interview , i want you to help me plan it, and implement it,
> Its pretty straight forward, we will need postgress, docker compose ready
> python based , NLP and llm extractor and classifier, it needs to ve S.O.L.I.D no file passes 400 rows. has one responsibility, each function has only one reason to change open for extending closed for modification. type safe code should be 30% of entire code 70% should be tests, no other agent / developer should be able to break our code.
> for llm we need to have solid evaluators , traces locally , pydantic objects lets start planning sending yoy the interview file learn it most important is to answer on business requirements.

**2.** (attached the assignment PDF, `Senior_SWE_Home_Assignment.pdf`)

**3.**
> Basiclly i would have given 1 file per pod , but since we are not going to raise eks here, will do it all in process or raise a sub process for each file while the main process is orchestration, the one thing that bugs me in this design is the kill switch to stop mid flight

**4.**
> yes sounds good 👌 lets go over entities design, documents, runs, ect list all entities we will need and full erd invision

**5.**
> arnt we bloating the tokens? isint char start and end enough?
>
> instead of job attempt just jobs , with status.
> whats the diff between jobs and stage job? unify them and add stage column
>
> we will also need to keep track on llm / model prompt version ect.. tokens in / out latency
>
> and on traces we will show maybe entire input outputs for debugging

**6.**
> i would like to save the doc file size as well , and i want us to decide what is the appropriate sizing to process and if bigger send to a normalizer func that splits to parts since i was thinking if we get a doc of 100 mega i think its too big for llm

**7.**
> yes it works . i want us to get back to schema, i want our nlp and everything to be easily extended by the entire team not just developers, researches and product without additional deploy, so i want extanded entity ruler evaluation for the spAcy and prompts
>
> all in the db , seeded from jsons in code,
>
> and spaCy needs to put confidence column as well so we will have
> high
> low
> review
>
> where our llm will know to go over low and review and go over contextual entities
> and in those cases llm should be fed with entire section paragraph
>
> and we can think of escalation layers
> from low cost to high where we feed more context / bigger model

**8.**
> i think i would like to be more specific in config and split it to prompts and evaluators
>
> and instead of eval cases "golden set"
>
> and eval runs lets keep json locally not on db .

**9.**
> evaluator belongs to spacy it extands its a rule based

**10.**
> yes we would also need llm as a judge and a structure for the entire evaluation process
> maybe we have too many evaluation words and our db table should be named spacy entityRuler

**11.**
> the category list should include all spacy defaults .

**12.**
> lets create the documents needed erd and interfaces functional and dependencies needed , i do want us to use real llm ( you can use and interface for it( locally use prompting cli yourself, and put apikey in env and ill put a key there later and will send them for testing ) and lmk if i am missing any doc
> diagrams needed
> erd  and indexing .
> data flow
> workflow / event components flow,
> error handling and recovery flow ,
> security ,
> monitoring on each stage/feature with bottlenecks alerting

**13.** (set as a session goal: "verify we covered all requirements from interview document")
> verified?

**14.** (in answer to "Do you approve the design so I can write the implementation plan and start building?")
> yep. i think we might want to classify every number we see in document usually numbers are important

**15.** (sent while Task 17, evaluation, was being built; 13 document files and one `ground_truth` file attached)
> here is the golden sets, please analyse them  extract + classify all tokens yourself seed the golden set ( each should have expected tokens) then run the system evals to see it catches everything, then run them from /process api you built, check all route , make a nice ui, and claude cmd see all is as expected, then your /goal is to finish the interview requirements and tests with 30 different documents from the web, that are not the golden set, see we are not in overfitting. before each test , analyse the previous, learn and improve. we want to make any error once and grow our platform from it

### Work done under prompt 15 (notes)

- Held-out test set: 30 web documents (`data/heldout/sources.json`, fetched by
  `scripts/fetch_heldout.py`), annotated blind by two separate annotator agents that were
  given only `data/golden/ANNOTATION_GUIDELINES.md` and the documents, and were told not to
  read the source code, the seeds, or any system output.
- Each held-out document is run once before anything is learned from it; that first-pass
  score is appended to `data/heldout/first_pass.jsonl` and never overwritten.
- Outcome of the held-out loop: first-pass span F1 0.858 (documents 1 to 10), 0.863 (11 to
  20), 0.928 (21 to 30); after the loop all thirty score 0.957 with label accuracy 0.991.
  Every lesson became a general rule with a unit test and had to pass the golden gate; two
  rules that contradicted the golden set's convention were reverted. Classifier prompt
  versions 4 and 5 were gated on the real model (`eval_reports/`).
- Test expansion: four agents wrote tests in parallel, one per layer, each told that
  padding is not acceptable and that a suspected bug must be reported as a strict xfail
  rather than fixed. They reported 26 suspected bugs; 25 were fixed in the source against
  their failing tests and one was a naming convention, now pinned by a test.
- A final independent agent reviewed the whole branch against the assignment PDF.

**16.** (sent after a usage-limit pause, while the final review's fixes were in progress)
> Ok we are back on , please continue,
> when finished i want to see an artifact  report of all docs you did and entities classified, token usage per doc , latency,
>
> and a different doc showing the coverage of the interview requirements

### Work done under prompt 16 (notes)

- The final review's Important findings were fixed test-first (lock order between a
  submission and the workers, stub classifier as the default, a recovery scenario that
  could not see re-sent tokens) or recorded as rulings in the decisions log.
- Two private reports were made outside the repository: a dashboard of the 43 real-model
  runs (per document: tokens, model calls and token usage, stage durations, scores, and
  the classified entities), built from `eval_reports/e2e-*.json` and the `llm_calls` and
  `tokens` tables; and a requirement-by-requirement coverage document against the
  assignment PDF.

**17.** (the ground-truth file attached again)
> see ground truth check all entities were extracted and if not report root cause

### Work done under prompt 17 (notes)

- The attached file is the same as `data/golden/ground_truth.json`: 661 entities in 12
  documents. Two of them, `business_large_a` and `business_large_b`, were never attached to
  the session, so they were not in `data/golden/documents/` and were never evaluated.
- The current extractor, run on all 12 (the two missing texts read from the user's own
  copy), found 659 of 661 spans exactly. Both misses were "Isabel Moreno" at the start of a
  sentence in the press documents: spaCy found only "Moreno", and the proper-noun step
  grew the span to the capitalised run but then dropped any word that opens a sentence.
  That rule was written for "Contact Laura Bianchi", where the opener is a verb.
- Fixed test-first: a sentence-opening word is kept when the run is two words and the
  model found the second one alone. 661 of 661 after the fix; held-out extraction
  unchanged.

**18.**
> i also want to see in report now correctess field and score , a doc is correct only when score is above 0.9 .
> so we need llm as a judge on all classification
> that runs against the doc and verify
> that all was extracted correctly,
> also keep judge latency, input in input out , we can expect the size of the doc + prompts on input in as verifications
>
> and if correctness is less then 0.9
>
> lets fix root cause /goal our process and evals should meet llm as a judge required score , show scoring in report and flow total score . tagged by commit hash

(Answer to the follow-up question "where should the judge run": evaluation only, not as a
pipeline stage.)

**19.**
> make sure we update the design docs with the llm as a judge verification loop, and monitoring per commit tag , artifact expected

**20.**
> make the score threshold configurable in env

**21.**
> i want to enhance the verification and stability, when a request comes in i want to see we have all
> validations in place,
> and request json is saved as file and queue peoperly
> so
> if stopped mid request for some reason can continue as expected , all stages should have logs to
> file for debugability and monitor for critical errors, logs should be analysed in artifact report

(Answer to the follow-up question "should the request JSON file be a copy for replay and
audit, or the inbox that drives processing":)

**22.**
> copy replay and add a route to delete proccessed files from requests, if needed to add column to db to know where files came from you can

**23.**
> yes go a head

**24.**
> request replay rejected
>
> was this was fixed? why it happend?

**25.**
> no leave it its a good example, cool,please make artifacts public and add them to readme and add thresholds for alerts for critical, on one line . on score degradation and show in red if "alert is on"
>
> then please review our project with fresh eyes and say what you would have done differently and what it would have improved ,

**26.**
> good commit and push

**27.**
> can you check if i left antropic api key in env? i added but i might have deleted them in that case can you undo delete in doc to restore them and well test the antropic path?

**28.**
> [API key redacted]
>
> dont put it in git / interview transcript!!
>
> ill revoke its permission after you test it

**29.**
> push
