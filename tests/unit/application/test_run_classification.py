"""The classification stage through its use case: rules first, then up the ladder in batches."""

from collections.abc import Mapping

from docpipe.application.classification_batch import RULE_REASONING
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
from docpipe.domain.enums import Category, JobStatus, LlmOutcome, RunStatus, Stage, TokenStatus
from tests.support.classification import Behaviour, SpyClassifier, respond
from tests.unit.application.conftest import HIGH, LOW, REVIEW, Phrases, World

TEXT = "John Smith works at Acme Corp.\n\nHe met Jane Doe in Paris. It rained.\n\nEnd note."
JOHN: Phrases = {"John Smith": ("PERSON", LOW)}
ACME: Phrases = {"Acme Corp": ("ORG", HIGH)}
JANE: Phrases = {"Jane Doe": ("PERSON", LOW)}
PARIS: Phrases = {"Paris": ("GPE", REVIEW)}
FIVE = "Ann ran. Bea sat. Cal ate. Dee hid. Eve won."
FIVE_NAMES: Phrases = {name: ("PERSON", LOW) for name in ("Ann", "Bea", "Cal", "Dee", "Eve")}


def by_model(confidence: Mapping[str, float]) -> Behaviour:
    """Each model answers every token with its own fixed confidence."""
    return lambda request: respond(request, confidence=confidence.get(request.model, 0.1))


def classify(world: World, phrases: Phrases, behaviour: Behaviour = respond, text: str = TEXT) -> (
    SpyClassifier
):  # fmt: skip
    job = world.extracted(text, phrases)
    spy = SpyClassifier(behaviour)
    world.classification(spy).execute(job.id, "classifier")
    return spy


def test_a_rule_certain_token_is_labelled_without_calling_the_model(world: World) -> None:
    spy = classify(world, ACME)
    (token,) = world.tokens()
    assert spy.requests == [] and world.state.calls == {}
    assert (token.status, token.classification, token.confidence, token.tier) == (
        TokenStatus.CLASSIFIED,
        Category.COMPANY,
        1.0,
        0,
    )
    assert (token.reasoning, token.llm_call_id) == (RULE_REASONING, None)
    assert token.classified_at == world.clock.now()


def test_a_confident_answer_at_the_first_llm_tier_is_stored_with_its_call(world: World) -> None:
    spy = classify(world, JOHN, lambda request: respond(request, 0.93, Category.PERSON))
    (token,) = world.tokens()
    (call_id,) = world.state.calls
    assert (token.status, token.classification, token.confidence, token.reasoning) == (
        TokenStatus.CLASSIFIED,
        Category.PERSON,
        0.93,
        "r",
    )
    assert (token.tier, token.llm_call_id) == (1, call_id)
    assert len(spy.requests) == 1


def test_the_request_carries_the_tiers_model_prompt_and_sentence_context(world: World) -> None:
    spy = classify(world, JOHN)
    (request,) = spy.requests
    (token,) = world.tokens()
    assert (request.model, request.prompt_template) == ("model-1", "Classify.")
    (asked,) = request.tokens
    assert (asked.token_id, asked.text, asked.nlp_entity_type) == (
        token.id,
        "John Smith",
        "PERSON",
    )
    assert asked.context == "John Smith works at Acme Corp."


def test_finishing_completes_the_run_and_closes_the_job(world: World) -> None:
    world.clock.advance(3)
    classify(world, {**JOHN, **ACME, **JANE})
    run, job = world.run(), world.job(Stage.CLASSIFICATION)
    assert (run.status, run.completed_at) == (RunStatus.COMPLETED, world.clock.now())
    assert (run.total_tokens, run.processed_count, run.failed_count) == (3, 3, 0)
    assert (job.status, job.attempts, job.lease_owner, job.last_error) == (
        JobStatus.SUCCEEDED,
        1,
        None,
        None,
    )


def test_an_unconfident_answer_climbs_to_the_next_tier_with_wider_context(world: World) -> None:
    spy = classify(world, JANE, by_model({"model-1": 0.79, "model-2": 0.8}))
    (token,) = world.tokens()
    assert [request.model for request in spy.requests] == ["model-1", "model-2"]
    assert [request.tokens[0].context for request in spy.requests] == [
        "He met Jane Doe in Paris.",
        "He met Jane Doe in Paris. It rained.",
    ]
    assert (token.status, token.tier, token.confidence) == (TokenStatus.CLASSIFIED, 2, 0.8)
    calls = list(world.state.calls.values())
    assert [item.call.tier for item in calls] == [1, 2]
    assert token.llm_call_id == calls[1].call.id, "the call that decided, not the one that doubted"


def test_the_top_tier_sees_the_neighbouring_paragraphs(world: World) -> None:
    spy = classify(world, JANE, by_model({"model-3": 0.7}))
    assert spy.requests[-1].model == "model-3"
    assert spy.requests[-1].tokens[0].context == TEXT
    assert world.tokens()[0].tier == 3


def test_a_token_no_tier_is_sure_about_is_flagged_with_the_top_tiers_answer(
    world: World,
) -> None:
    spy = classify(world, JANE, by_model({"model-3": 0.69}))
    (token,) = world.tokens()
    assert [request.model for request in spy.requests] == ["model-1", "model-2", "model-3"]
    assert (token.status, token.classification, token.tier) == (
        TokenStatus.NEEDS_REVIEW,
        Category.PERSON,
        3,
    )
    assert (token.confidence, token.reasoning) == (0.69, "r"), "the reviewer sees the best guess"
    assert token.llm_call_id == list(world.state.calls)[-1]
    run = world.run()
    assert (run.status, run.processed_count, run.failed_count) == (RunStatus.COMPLETED, 1, 0)


def test_a_review_band_token_skips_the_cheapest_llm_tier(world: World) -> None:
    spy = classify(world, PARIS)
    assert [request.model for request in spy.requests] == ["model-2"]
    assert world.tokens()[0].tier == 2


def test_tiers_are_worked_lowest_first(world: World) -> None:
    spy = classify(world, {**PARIS, **JOHN, **ACME, **JANE})
    assert [(r.model, [t.text for t in r.tokens]) for r in spy.requests] == [
        ("model-1", ["John Smith", "Jane Doe"]),
        ("model-2", ["Paris"]),
    ]
    by_text = {token.text: token for token in world.tokens()}
    assert by_text["Acme Corp"].llm_call_id is None and by_text["Acme Corp"].tier == 0


def test_tokens_escalated_into_a_tier_join_that_tiers_own_tokens(world: World) -> None:
    spy = classify(world, {**JANE, **PARIS}, by_model({"model-2": 0.9}))
    assert [(r.model, [t.text for t in r.tokens]) for r in spy.requests] == [
        ("model-1", ["Jane Doe"]),
        ("model-2", ["Jane Doe", "Paris"]),
    ]


def test_a_tier_is_asked_in_batches_of_its_size_in_document_order(world: World) -> None:
    world.use_ladder(batch_size=2)
    spy = classify(world, FIVE_NAMES, text=FIVE)
    assert [[t.text for t in r.tokens] for r in spy.requests] == [
        ["Ann", "Bea"],
        ["Cal", "Dee"],
        ["Eve"],
    ]
    assert world.run().processed_count == 5 and len(world.state.calls) == 3


def test_every_token_points_at_the_call_of_its_own_batch(world: World) -> None:
    world.use_ladder(batch_size=2)
    classify(world, FIVE_NAMES, text=FIVE)
    call_ids = list(world.state.calls)
    assert [token.llm_call_id for token in world.tokens()] == [
        call_ids[0],
        call_ids[0],
        call_ids[1],
        call_ids[1],
        call_ids[2],
    ]


def test_the_run_keeps_the_ladder_it_was_submitted_with(world: World) -> None:
    job = world.extracted(FIVE, FIVE_NAMES)
    world.use_ladder(batch_size=1, thresholds=(0.99,))
    spy = SpyClassifier()
    world.classification(spy).execute(job.id, "classifier")
    assert [len(request.tokens) for request in spy.requests] == [5]
    assert {token.status for token in world.tokens()} == {TokenStatus.CLASSIFIED}


def test_a_token_the_answer_leaves_out_climbs_while_the_others_are_stored(world: World) -> None:
    def first_tier_forgets_bea(request: ClassificationRequest) -> ClassificationResponse:
        full = respond(request)
        if request.model != "model-1":
            return full
        kept = [r for r, t in zip(full.results, request.tokens, strict=True) if t.text != "Bea"]
        return full.model_copy(update={"results": kept})

    spy = classify(world, FIVE_NAMES, first_tier_forgets_bea, text=FIVE)
    by_text = {token.text: token for token in world.tokens()}
    assert [[t.text for t in r.tokens] for r in spy.requests] == [
        ["Ann", "Bea", "Cal", "Dee", "Eve"],
        ["Bea"],
    ]
    assert (by_text["Bea"].tier, by_text["Ann"].tier) == (2, 1)
    assert world.run().processed_count == 5


def test_an_answer_for_a_token_that_was_not_asked_about_is_ignored(world: World) -> None:
    job = world.extracted(TEXT, {**JOHN, **PARIS})
    paris_id = world.tokens()[1].id

    def also_answers_paris(request: ClassificationRequest) -> ClassificationResponse:
        full = respond(request, category=Category.PERSON)
        if request.model != "model-1":
            return respond(request, category=Category.GPE)
        stray = full.results[0].model_copy(update={"token_id": paris_id})
        return full.model_copy(update={"results": [*full.results, stray]})

    world.classification(SpyClassifier(also_answers_paris)).execute(job.id, "classifier")
    john, paris = world.tokens()
    assert (john.classification, john.tier) == (Category.PERSON, 1)
    assert (paris.classification, paris.tier) == (Category.GPE, 2)


def test_a_confident_not_entity_answer_is_stored_as_the_classification(world: World) -> None:
    classify(world, JOHN, lambda request: respond(request, 0.9, Category.NOT_ENTITY))
    (token,) = world.tokens()
    assert (token.status, token.classification) == (TokenStatus.CLASSIFIED, Category.NOT_ENTITY)


def test_a_token_on_a_tier_the_ladder_lacks_goes_to_review_without_a_call(world: World) -> None:
    world.use_ladder(thresholds=(0.8,))
    spy = classify(world, {**PARIS, **JOHN})
    john, paris = world.tokens()
    assert [[t.text for t in r.tokens] for r in spy.requests] == [["John Smith"]]
    assert (paris.status, paris.classification, paris.llm_call_id) == (
        TokenStatus.NEEDS_REVIEW,
        Category.UNKNOWN,
        None,
    )
    assert john.status is TokenStatus.CLASSIFIED
    assert (world.run().status, world.run().processed_count) == (RunStatus.COMPLETED, 2)


def test_with_one_llm_tier_an_unconfident_answer_goes_straight_to_review(world: World) -> None:
    world.use_ladder(thresholds=(0.8,))
    spy = classify(world, JOHN, by_model({"model-1": 0.5}))
    assert len(spy.requests) == 1
    assert world.tokens()[0].status is TokenStatus.NEEDS_REVIEW


def test_with_a_rules_only_ladder_llm_band_tokens_all_go_to_review(world: World) -> None:
    world.use_ladder(thresholds=())
    spy = classify(world, {**JOHN, **ACME})
    john, acme = world.tokens()
    assert spy.requests == []
    assert (john.status, acme.status) == (TokenStatus.NEEDS_REVIEW, TokenStatus.CLASSIFIED)


def test_a_run_without_tokens_completes_without_any_call(world: World) -> None:
    spy = classify(world, {})
    assert spy.requests == []
    assert (world.run().status, world.run().processed_count) == (RunStatus.COMPLETED, 0)
    assert world.job(Stage.CLASSIFICATION).status is JobStatus.SUCCEEDED


def test_each_call_is_recorded_with_its_cost_and_the_exact_exchange(world: World) -> None:
    classify(world, JOHN)
    (token,) = world.tokens()
    (stored,) = world.state.calls.values()
    call = stored.call
    assert (call.job_id, call.tier, call.provider, call.model, call.prompt_id) == (
        world.job(Stage.CLASSIFICATION).id,
        1,
        "spy",
        "model-1",
        world.prompt_id,
    )
    assert (call.input_tokens, call.output_tokens, call.latency_ms) == (100, 20, 30)
    assert (call.outcome, call.error, call.created_at) == (LlmOutcome.OK, None, world.clock.now())
    assert stored.request == {"model": "model-1", "token_ids": [str(token.id)]}
    assert stored.response == {"n": 1}


def test_running_a_finished_classification_again_asks_nothing(world: World) -> None:
    job = world.extracted(TEXT, JOHN)
    world.classification(SpyClassifier()).execute(job.id, "classifier")
    again = SpyClassifier()
    world.classification(again).execute(job.id, "classifier")
    assert again.requests == [] and world.run().processed_count == 1
