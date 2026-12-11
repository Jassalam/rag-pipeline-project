"""Command line entry point: ``uv run python -m src.cli --help``."""

from collections import Counter

import click

from .config import COLLECTION_NAME, Settings
from .index import SentenceTransformerEmbedder, build_index, open_client
from .ingestion import chunk_documents, load_documents


def _load_chunks(settings: Settings):
    documents = load_documents(settings.knowledge_base_dir)
    chunks = chunk_documents(
        documents, settings.chunk_max_words, settings.chunk_overlap_words
    )
    return documents, chunks


def _print_summary(documents, chunks) -> None:
    per_doc = Counter(c.document_id for c in chunks)
    words = [c.word_count for c in chunks]
    click.echo(f"Documents: {len(documents)}   Chunks: {len(chunks)}")
    click.echo(
        f"Words per chunk: min {min(words)}, max {max(words)}, "
        f"mean {sum(words) / len(words):.1f}\n"
    )
    click.echo(f"{'document_id':<28}{'chunks':>6}  title")
    for doc in documents:
        click.echo(f"{doc.document_id:<28}{per_doc[doc.document_id]:>6}  {doc.title}")


@click.group()
def cli() -> None:
    """Northstar support RAG pipeline."""


@cli.command("build-index")
def build_index_cmd() -> None:
    """Rebuild the Qdrant index from data/knowledge_base/."""

    settings = Settings.from_env()
    documents, chunks = _load_chunks(settings)
    _print_summary(documents, chunks)
    embedder = SentenceTransformerEmbedder(
        settings.embedding_model, settings.embedding_revision
    )
    client = open_client(settings.index_path)
    try:
        count = build_index(client, chunks, embedder)
    finally:
        client.close()
    click.echo(
        f"\nIndexed {count} chunks into collection '{COLLECTION_NAME}'\n"
        f"  model:  {embedder.name} ({embedder.dimension} dims, cosine)\n"
        f"  path:   {settings.index_path}"
    )


@cli.command("inspect")
@click.option("--chunk-id", default=None, help="Show this chunk, e.g. billing-refunds#1")
def inspect_cmd(chunk_id: str | None) -> None:
    """Print the chunk summary and one sample chunk with its metadata.

    Reads the stored payload from the index, so it shows exactly what
    retrieval will return.
    """

    settings = Settings.from_env()
    documents, chunks = _load_chunks(settings)
    _print_summary(documents, chunks)

    client = open_client(settings.index_path)
    try:
        if not client.collection_exists(COLLECTION_NAME):
            raise click.ClickException("No index found. Run `build-index` first.")
        stored = client.count(COLLECTION_NAME, exact=True).count
        points, _ = client.scroll(COLLECTION_NAME, limit=1000, with_payload=True)
    finally:
        client.close()

    if stored != len(chunks):
        click.echo(
            f"\nWARNING: index holds {stored} chunks but sources yield "
            f"{len(chunks)}; run `build-index`."
        )
    by_id = {p.payload["chunk_id"]: p.payload for p in points}
    target = chunk_id or chunks[0].chunk_id
    if target not in by_id:
        raise click.ClickException(f"Chunk {target!r} not found in the index.")
    click.echo("\nSample chunk (from the index):")
    for key, value in by_id[target].items():
        click.echo(f"  {key:<12} {value}")


@cli.command("ask")
@click.argument("question")
@click.option(
    "--mode",
    type=click.Choice(["auto", "extractive", "llm"]),
    default=None,
    help="Override RAG_GENERATION_MODE (auto = llm if an API key is set).",
)
@click.option("--evidence/--no-evidence", default=True, help="Show retrieved chunks.")
def ask_cmd(question: str, mode: str | None, evidence: bool) -> None:
    """Answer QUESTION from the knowledge base, with citations, or abstain."""

    from dataclasses import replace

    from .pipeline import Pipeline

    settings = Settings.from_env()
    if mode:
        settings = replace(settings, generation_mode=mode)
    if settings.use_llm and not settings.llm_api_key_set:
        raise click.ClickException(
            f"LLM mode needs an API key for LLM_PROVIDER={settings.llm_provider}."
        )
    with Pipeline.from_settings(settings) as pipeline:
        result = pipeline.answer(question)

    click.echo(f"Status: {result.status}" + (f" ({result.reason})" if result.reason else ""))
    click.echo(f"Mode:   {result.mode}")
    if result.top_score is not None:
        click.echo(
            f"Gates:  top score {result.top_score:.3f} (min {settings.min_score}), "
            f"term coverage {result.term_coverage:.2f} (min {settings.min_term_coverage})"
        )
    click.echo(f"\n{result.answer}\n")
    if result.citations:
        click.echo(f"Citations: {', '.join(result.citations)}")
    for event in result.safety_events:
        click.echo(f"Safety event: {event}")
    if evidence and result.retrieved:
        click.echo("\nRetrieved (safe top-k; * = passed to the generator):")
        used = {h.chunk.chunk_id for h in result.context}
        for hit in result.retrieved:
            mark = "*" if hit.chunk.chunk_id in used else " "
            click.echo(f"  {mark} {hit.score:.3f}  {hit.chunk.chunk_id}")


@cli.command("evaluate")
@click.option(
    "--set", "question_set", type=click.Choice(["final", "calibration"]), default="final",
    help="final = questions.json, calibration = calibration.json.",
)
@click.option("--mode", type=click.Choice(["auto", "extractive", "llm"]), default=None)
@click.option(
    "--report/--no-report", default=True,
    help="Update the generated block of reports/evaluation_report.md (final set only).",
)
def evaluate_cmd(question_set: str, mode: str | None, report: bool) -> None:
    """Run every labelled question through the full pipeline and score it."""

    from dataclasses import replace

    from .config import PROJECT_ROOT
    from .evaluation import evaluate, load_cases, render_markdown, write_json, write_report
    from .pipeline import Pipeline

    settings = Settings.from_env()
    if mode:
        settings = replace(settings, generation_mode=mode)
    filename = "questions.json" if question_set == "final" else "calibration.json"
    cases = load_cases(PROJECT_ROOT / "data" / "evaluation" / filename)
    with Pipeline.from_settings(settings) as pipeline:
        rows, summary = evaluate(pipeline, cases)
        generation = pipeline.generator.mode
    config = {
        "question set": filename,
        "embedding model": f"{settings.embedding_model}@{settings.embedding_revision}",
        "vector store": "Qdrant local mode, cosine",
        "chunking": f"paragraphs, max {settings.chunk_max_words} words, "
        f"overlap {settings.chunk_overlap_words}",
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "context_min_score": settings.context_min_score,
        "min_term_coverage": settings.min_term_coverage,
        "generation": generation,
    }
    markdown = render_markdown(rows, summary, config)
    stem = "evaluation" if question_set == "final" else "calibration"
    write_json(PROJECT_ROOT / "reports" / f"{stem}_results.json", rows, summary, config)
    if report and question_set == "final":
        write_report(PROJECT_ROOT / "reports" / "evaluation_report.md", markdown)
    click.echo(markdown)


@cli.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True,
              help="Use 0.0.0.0 only inside a container or trusted network.")
@click.option("--port", default=8000, show_default=True, type=int)
@click.option("--reload", is_flag=True, help="Restart on code changes (development).")
def serve_cmd(host: str, port: int, reload: bool) -> None:
    """Start the web app and API (open http://HOST:PORT)."""

    import uvicorn

    uvicorn.run("src.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    cli()
