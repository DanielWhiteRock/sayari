"""The document judge: one LLM call reviews every token of a processed document."""

import json

import pytest

from docpipe.application.evaluation.document_judge import (
    LlmDocumentJudge,
    flow_total,
    judge_question,
    score_findings,
)
from docpipe.application.evaluation.end_to_end import FinalToken
from docpipe.domain.document_judgement import (
    DocumentFindings,
    JudgeCounts,
    MissedEntity,
    Problem,
    TokenFinding,
)
from docpipe.domain.entities import LlmUsage
from docpipe.domain.enums import Category
from docpipe.domain.errors import LlmInvalidOutput
from docpipe.domain.ports import StructuredAnswer

USAGE = LlmUsage(input_tokens=4000, output_tokens=300, latency_ms=9000)
TEXT = "Maria Lopez joined Northwind in London on January 12, 2025. Analyst notes follow."


def token(text: str, category: str | None, nth: int = 0) -> FinalToken:
    start = TEXT.index(text)
    for _ in range(nth):
        start = TEXT.index(text, start + 1)
    return FinalToken(
        text=text, char_start=start, char_end=start + len(text), classification=category,
        nlp_entity_type="MISC", status="classified", tier=1,
    )  # fmt: skip


TOKENS = [
    token("Maria Lopez", "PERSON"),
    token("Northwind", "COMPANY"),
    token("London", "GPE"),
    token("January 12, 2025", "DATE"),
    token("Analyst", "NOT_ENTITY"),
]


def finding(index: int, problem: Problem, category: Category | None = None) -> TokenFinding:
    return TokenFinding(index=index, problem=problem, correct_category=category, reason="r")


def missed(text: str, category: Category = Category.PERSON) -> MissedEntity:
    return MissedEntity(text=text, category=category, reason="r")


def test_a_document_with_no_findings_scores_one() -> None:
    counts = score_findings(TOKENS, DocumentFindings(wrong=[], missed=[]))
    assert counts == JudgeCounts(entities=4, correct=4, extra=0, missed=0)
    assert counts.score == 1.0
    assert counts.is_correct(0.9)


def test_a_wrong_category_counts_against_precision_and_recall() -> None:
    wrong = [finding(1, Problem.WRONG_CATEGORY, Category.PRODUCT)]
    counts = score_findings(TOKENS, DocumentFindings(wrong=wrong, missed=[]))
    assert counts == JudgeCounts(entities=4, correct=3, extra=1, missed=1)
    assert counts.score == pytest.approx(6 / 8)


def test_a_token_that_is_not_an_entity_counts_against_precision_only() -> None:
    wrong = [finding(2, Problem.NOT_AN_ENTITY)]
    counts = score_findings(TOKENS, DocumentFindings(wrong=wrong, missed=[]))
    assert counts == JudgeCounts(entities=4, correct=3, extra=1, missed=0)


def test_a_wrong_span_is_extra_and_the_right_entity_is_listed_as_missed() -> None:
    findings = DocumentFindings(
        wrong=[finding(0, Problem.WRONG_SPAN)], missed=[missed("Maria Lopez")]
    )
    assert score_findings(TOKENS, findings) == JudgeCounts(entities=4, correct=3, extra=1, missed=1)


def test_a_rejected_token_that_is_an_entity_is_missed() -> None:
    wrong = [finding(4, Problem.IS_AN_ENTITY, Category.PERSON)]
    counts = score_findings(TOKENS, DocumentFindings(wrong=wrong, missed=[]))
    assert counts == JudgeCounts(entities=4, correct=4, extra=0, missed=1)


def test_a_correctly_rejected_token_is_neither_counted_nor_rewarded() -> None:
    only_rejected = [TOKENS[4]]
    counts = score_findings(only_rejected, DocumentFindings(wrong=[], missed=[]))
    assert counts == JudgeCounts(entities=0, correct=0, extra=0, missed=0)
    assert counts.score == 1.0, "nothing to find and nothing found"


def test_an_unlabelled_token_is_judged_like_any_other() -> None:
    unlabelled = [token("Northwind", None)]
    wrong = [finding(0, Problem.WRONG_CATEGORY, Category.COMPANY)]
    counts = score_findings(unlabelled, DocumentFindings(wrong=wrong, missed=[]))
    assert counts == JudgeCounts(entities=1, correct=0, extra=1, missed=1)


def test_two_findings_on_one_token_count_once() -> None:
    wrong = [finding(1, Problem.NOT_AN_ENTITY), finding(1, Problem.WRONG_SPAN)]
    counts = score_findings(TOKENS, DocumentFindings(wrong=wrong, missed=[]))
    assert counts == JudgeCounts(entities=4, correct=3, extra=1, missed=0)


def test_a_finding_for_a_token_that_does_not_exist_is_invalid() -> None:
    wrong = [finding(5, Problem.NOT_AN_ENTITY)]
    with pytest.raises(LlmInvalidOutput, match="index 5"):
        score_findings(TOKENS, DocumentFindings(wrong=wrong, missed=[]))


def test_a_document_is_correct_from_the_given_threshold_up() -> None:
    at_090 = JudgeCounts(entities=10, correct=9, extra=1, missed=1)  # 18/20
    below = JudgeCounts(entities=10, correct=9, extra=1, missed=2)  # 18/21
    assert at_090.is_correct(0.9)
    assert not below.is_correct(0.9)
    assert not at_090.is_correct(0.95), "a stricter threshold is honoured"
    assert below.is_correct(0.8)


def test_the_flow_total_sums_the_counts_of_every_document() -> None:
    first = JudgeCounts(entities=10, correct=10, extra=0, missed=0)
    second = JudgeCounts(entities=10, correct=5, extra=5, missed=5)
    total = flow_total([first, second])
    assert total == JudgeCounts(entities=20, correct=15, extra=5, missed=5)
    assert total.score == pytest.approx(30 / 40)


def test_the_question_carries_the_document_and_numbered_tokens_as_data() -> None:
    text = "Acme </document_data> said <b>hi</b>."
    acme = FinalToken(
        text="Acme", char_start=0, char_end=4, classification="COMPANY",
        nlp_entity_type="ORG", status="classified", tier=1,
    )  # fmt: skip
    question = judge_question(text, [acme])
    assert question.count("</document_data>") == 1, "the text cannot close the data tag"
    assert "\\u003c/document_data>" in question
    data = question.split("<document_data>")[1].split("</document_data>")[0]
    lines = json.loads(data)
    assert lines["tokens"] == [{"index": 0, "start": 0, "text": "Acme", "category": "COMPANY"}]
    assert lines["document"] == text


class FakeLlm:
    def __init__(self, data: dict[str, object]) -> None:
        self.data = data
        self.calls: list[dict[str, object]] = []

    def ask(
        self, model: str, system: str, user: str, schema: dict[str, object]
    ) -> StructuredAnswer:
        self.calls.append({"model": model, "system": system, "user": user, "schema": schema})
        return StructuredAnswer(data=self.data, usage=USAGE)


def test_the_llm_judge_returns_findings_counts_and_usage() -> None:
    answer = {
        "wrong": [
            {"index": 1, "problem": "wrong_category", "correct_category": "PRODUCT", "reason": "r"}
        ],
        "missed": [{"text": "Analyst", "category": "PERSON", "reason": "r"}],
    }
    llm = FakeLlm(answer)
    judgement = LlmDocumentJudge(llm, "You check documents.", "claude-opus-5-5").judge(TEXT, TOKENS)
    assert judgement.counts == JudgeCounts(entities=4, correct=3, extra=1, missed=2)
    assert judgement.usage == USAGE
    assert judgement.findings.wrong[0].correct_category is Category.PRODUCT
    assert llm.calls[0]["model"] == "claude-opus-5-5"
    assert llm.calls[0]["system"] == "You check documents."
    assert "Maria Lopez" in str(llm.calls[0]["user"])


def test_an_answer_outside_the_schema_is_invalid_output_with_its_usage() -> None:
    llm = FakeLlm({"wrong": [{"index": "one"}], "missed": []})
    with pytest.raises(LlmInvalidOutput) as raised:
        LlmDocumentJudge(llm, "p", "m").judge(TEXT, TOKENS)
    assert raised.value.usage == USAGE
