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


if __name__ == "__main__":
    cli()
