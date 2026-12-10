import pytest
from rag_fakes import KB_DIR

from src.evaluation import (
    BEGIN,
    END,
    Case,
    is_literally_supported,
    score_case,
    summarise,
    write_report,
)
from src.ingestion import chunk_documents, load_documents
from src.pipeline import Answer
from src.retrieval import Hit

CHUNKS = {c.chunk_id: c for c in chunk_documents(load_documents(KB_DIR))}


def hit(chunk_id, score=0.9):
    return Hit(CHUNKS[chunk_id], score)


def answered(hits, text, citations, mode="extractive"):
    return Answer(
        question="q", status="answered", answer=text, citations=citations,
        retrieved=hits, context=hits, top_score=hits[0].score, mode=mode,
    )


SUPPORTED = Case("s1", "q", ["billing-refunds"], ["invoice number", "30"], False)
UNSUPPORTED = Case("u1", "q", [], [], True)


def test_supported_answer_scores_rank_recall_relevance_and_faithfulness():
    hits = [hit("invoice-corrections#1"), hit("billing-refunds#0")]
    text = f"{CHUNKS['billing-refunds#0'].text} [billing-refunds]"
    row = score_case(SUPPORTED, answered(hits, text, ["billing-refunds"]))
    assert row.first_rank == 2 and row.reciprocal_rank == 0.5 and row.recall == 1.0
    assert row.relevance == 1.0 and row.missing_terms == []
    assert row.citation_precision == 1.0
    assert row.faithful is True and row.decision_correct


def test_false_abstention_scores_zero_relevance_and_wrong_decision():
    result = Answer(question="q", status="abstained", answer="x",
                    retrieved=[hit("billing-refunds#0")], top_score=0.3)
    row = score_case(SUPPORTED, result)
    assert row.relevance == 0.0 and not row.decision_correct
    assert row.recall == 1.0  # retrieval is scored independently of the decision


@pytest.mark.parametrize(
    "status, correct", [("abstained", True), ("answered", False), ("rejected", False), ("blocked", False)]
)
def test_unsupported_decisions(status, correct):
    row = score_case(UNSUPPORTED, Answer(question="q", status=status, answer="x"))
    assert row.decision_correct is correct
    assert row.recall is None and row.relevance is None


def test_paraphrase_is_not_literally_supported():
    hits = [hit("billing-refunds#0")]
    assert not is_literally_supported("Send both payment IDs within a month. [billing-refunds]", hits)


def test_wrong_document_attribution_is_not_supported():
    hits = [hit("billing-refunds#0"), hit("invoice-corrections#0")]
    text = f"{CHUNKS['billing-refunds#0'].text} [invoice-corrections]"
    assert not is_literally_supported(text, hits)


def test_llm_answers_are_left_unrated_and_block_the_aggregate():
    hits = [hit("billing-refunds#0")]
    rows = [
        score_case(SUPPORTED, answered(hits, "Paraphrase. [billing-refunds]",
                                       ["billing-refunds"], mode="llm:groq/x")),
        score_case(SUPPORTED, answered(hits, f"{hits[0].chunk.text} [billing-refunds]",
                                       ["billing-refunds"])),
    ]
    assert rows[0].faithful is None
    assert summarise(rows)["faithfulness"] is None


def test_summary_counts_errors():
    rows = [
        score_case(UNSUPPORTED, Answer(question="q", status="answered", answer="x")),
        score_case(SUPPORTED, Answer(question="q", status="abstained", answer="x")),
    ]
    summary = summarise(rows)
    assert summary["false_answers"] == 1 and summary["false_abstentions"] == 1
    assert summary["decision_accuracy"] == 0.0


def test_write_report_preserves_hand_written_sections(tmp_path):
    path = tmp_path / "report.md"
    path.write_text(f"# R\n\nIntro\n\n{BEGIN}\nold\n{END}\n\n## Analysis\nkeep me\n")
    write_report(path, "NEW TABLE\n")
    text = path.read_text()
    assert "NEW TABLE" in text and "old" not in text
    assert text.startswith("# R\n\nIntro") and text.endswith("## Analysis\nkeep me\n")
