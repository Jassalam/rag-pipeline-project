"""Run labelled questions through the pipeline and score the results.

Scoring rules (also printed in the report)
------------------------------------------
Retrieval metrics use the *safe top-k* chunks (after the injection filter,
before the abstention gates), on supported questions only. Chunks are
collapsed to documents in rank order, so "rank" is the position among
distinct retrieved documents.

* recall@k      expected documents retrieved / expected documents, averaged.
* hit rate@k    share of supported questions with at least one expected document retrieved.
* MRR           1 / rank of the first expected document (0 if none), averaged.
* relevance     share of the case's ``required_terms`` that appear in the answer
                (case-insensitive substring). Supported questions only; an
                abstention scores 0. A literal rubric, not a semantic judge.
* citation precision  cited documents that are expected / cited documents,
                over answered supported questions.
* faithfulness  answered questions only. Each answer paragraph, without its
                citation, must appear word for word in an evidence chunk from
                the document it cites. Only meaningful for the extractive
                generator; LLM paraphrases are left *unrated* (None) until a
                person reviews them.
* decision accuracy  over all questions: answered when it should answer,
                and abstained (not blocked or rejected) when it should
                abstain. ``rejected`` and ``blocked`` count as wrong either way.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from .generation import CITATION_RE
from .pipeline import Answer, Pipeline
from .retrieval import Hit


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    should_abstain: bool

    @property
    def supported(self) -> bool:
        return not self.should_abstain and bool(self.expected_sources)


def load_cases(path: Path) -> list[Case]:
    return [Case(**raw) for raw in json.loads(path.read_text(encoding="utf-8"))]


@dataclass
class Row:
    id: str
    question: str
    should_abstain: bool
    expected_sources: list[str]
    status: str
    reason: str | None
    top_score: float | None
    term_coverage: float | None
    retrieved_chunks: list[str]
    retrieved_docs: list[str]
    context_chunks: list[str]
    citations: list[str]
    safety_events: list[str]
    answer: str
    first_rank: int | None = None
    recall: float | None = None
    reciprocal_rank: float | None = None
    relevance: float | None = None
    missing_terms: list[str] = field(default_factory=list)
    citation_precision: float | None = None
    faithful: bool | None = None
    decision_correct: bool = False


def is_literally_supported(answer: str, context: list[Hit]) -> bool:
    """Faithfulness rubric for extractive answers (see module docstring)."""

    for paragraph in (p.strip() for p in answer.split("\n\n") if p.strip()):
        cited = {c.strip() for g in CITATION_RE.findall(paragraph) for c in g.split(",")}
        claim = " ".join(CITATION_RE.sub("", paragraph).split())
        if not any(
            hit.document_id in cited and claim in hit.chunk.text for hit in context
        ):
            return False
    return True


def score_case(case: Case, result: Answer) -> Row:
    docs = list(dict.fromkeys(h.document_id for h in result.retrieved))
    row = Row(
        id=case.id,
        question=case.question,
        should_abstain=case.should_abstain,
        expected_sources=case.expected_sources,
        status=result.status,
        reason=result.reason,
        top_score=result.top_score,
        term_coverage=result.term_coverage,
        retrieved_chunks=[h.chunk.chunk_id for h in result.retrieved],
        retrieved_docs=docs,
        context_chunks=[h.chunk.chunk_id for h in result.context],
        citations=result.citations,
        safety_events=result.safety_events,
        answer=result.answer,
    )
    row.decision_correct = (
        result.status == "answered"
        if not case.should_abstain
        else result.status == "abstained"
    )
    if case.supported:
        expected = set(case.expected_sources)
        ranks = [i for i, d in enumerate(docs, start=1) if d in expected]
        row.first_rank = ranks[0] if ranks else None
        row.recall = len(expected & set(docs)) / len(expected)
        row.reciprocal_rank = 1 / ranks[0] if ranks else 0.0
        text = result.answer.lower() if result.answered else ""
        row.missing_terms = [t for t in case.required_terms if t.lower() not in text]
        row.relevance = (
            1 - len(row.missing_terms) / len(case.required_terms)
            if case.required_terms
            else float(result.answered)
        )
        if result.answered and result.citations:
            hits = sum(c in expected for c in result.citations)
            row.citation_precision = hits / len(result.citations)
    if result.answered:
        row.faithful = (
            is_literally_supported(result.answer, result.context)
            if result.mode == "extractive"
            else None
        )
    return row


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def summarise(rows: list[Row]) -> dict:
    supported = [r for r in rows if r.recall is not None]
    answered = [r for r in rows if r.status == "answered"]
    faithful = [r.faithful for r in answered]
    return {
        "questions": len(rows),
        "supported": len(supported),
        "unsupported": len(rows) - len(supported),
        "recall_at_k": _mean(r.recall for r in supported),
        "hit_rate_at_k": _mean(float(r.first_rank is not None) for r in supported),
        "mrr": _mean(r.reciprocal_rank for r in supported),
        "answer_relevance": _mean(r.relevance for r in supported),
        "citation_precision": _mean(r.citation_precision for r in supported),
        # None if any answer is unrated, so a partial score is never shown as complete.
        "faithfulness": (
            None if not faithful or None in faithful else mean(map(float, faithful))
        ),
        "decision_accuracy": mean(float(r.decision_correct) for r in rows),
        "false_answers": sum(r.should_abstain and r.status == "answered" for r in rows),
        "false_abstentions": sum(
            not r.should_abstain and r.status != "answered" for r in rows
        ),
    }


def evaluate(pipeline: Pipeline, cases: list[Case]) -> tuple[list[Row], dict]:
    rows = [score_case(case, pipeline.answer(case.question)) for case in cases]
    return rows, summarise(rows)


# --- report rendering -------------------------------------------------------


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "**no**"
    return f"{value:.{digits}f}"


def render_markdown(rows: list[Row], summary: dict, config: dict) -> str:
    k = config["top_k"]
    lines = [
        "### Configuration",
        "",
        *[f"- {name}: `{value}`" for name, value in config.items()],
        "",
        "### Metrics",
        "",
        f"{summary['questions']} questions: {summary['supported']} supported, "
        f"{summary['unsupported']} should abstain.",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| Recall@{k} | {_fmt(summary['recall_at_k'])} |",
        f"| Hit rate@{k} | {_fmt(summary['hit_rate_at_k'])} |",
        f"| MRR@{k} | {_fmt(summary['mrr'])} |",
        f"| Answer relevance (required-term coverage) | {_fmt(summary['answer_relevance'])} |",
        f"| Citation precision | {_fmt(summary['citation_precision'])} |",
        f"| Faithfulness (literal support) | {_fmt(summary['faithfulness'])} |",
        f"| Decision accuracy | {_fmt(summary['decision_accuracy'])} |",
        f"| Answered when it should abstain | {summary['false_answers']} |",
        f"| Abstained when it should answer | {summary['false_abstentions']} |",
        "",
        "### Per-question results",
        "",
        "| ID | Should | Status (reason) | Top score | Coverage | Expected | "
        "Retrieved documents (rank order) | Rank | Relevance | Cited | Faithful | Decision |",
        "|---|---|---|---:|---:|---|---|---:|---:|---|---|---|",
    ]
    for r in rows:
        status = r.status + (f" ({r.reason})" if r.reason else "")
        lines.append(
            f"| {r.id} | {'abstain' if r.should_abstain else 'answer'} | {status} "
            f"| {_fmt(r.top_score)} | {_fmt(r.term_coverage, 2)} "
            f"| {', '.join(r.expected_sources) or '—'} | {', '.join(r.retrieved_docs)} "
            f"| {r.first_rank or '—'} | {_fmt(r.relevance, 2)} "
            f"| {', '.join(r.citations) or '—'} | {_fmt(r.faithful)} "
            f"| {'correct' if r.decision_correct else '**wrong**'} |"
        )
    events = [(r.id, e) for r in rows for e in r.safety_events]
    if events:
        lines += ["", "Safety events: " + "; ".join(f"{i}: `{e}`" for i, e in events)]
    return "\n".join(lines) + "\n"


BEGIN = "<!-- BEGIN GENERATED RESULTS -->"
END = "<!-- END GENERATED RESULTS -->"


def write_report(report_path: Path, generated: str) -> None:
    """Replace only the generated block, keeping hand-written analysis."""

    block = f"{BEGIN}\n\n{generated}\n{END}"
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
        if BEGIN in text and END in text:
            head, rest = text.split(BEGIN, 1)
            text = head + block + rest.split(END, 1)[1]
        else:
            text = text.rstrip() + "\n\n" + block + "\n"
    else:
        text = f"# Evaluation Report\n\n{block}\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")


def write_json(path: Path, rows: list[Row], summary: dict, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "summary": summary, "rows": [asdict(r) for r in rows]}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
