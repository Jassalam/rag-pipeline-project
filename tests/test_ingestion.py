import hashlib
import re

import numpy as np
import pytest

from src.config import COLLECTION_NAME, PROJECT_ROOT
from src.index import build_index, open_client
from src.ingestion import Document, chunk_document, chunk_documents, load_documents

KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"


class FakeEmbedder:
    """Bag-of-words hashing embedder: no model download in tests."""

    name = "fake-hash"
    dimension = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1
            out[row] /= np.linalg.norm(out[row]) or 1.0
        return out


def test_loads_every_markdown_source():
    documents = load_documents(KB_DIR)
    assert len(documents) == len(list(KB_DIR.glob("*.md")))
    doc = next(d for d in documents if d.document_id == "billing-refunds")
    assert doc.title == "Refunds And Duplicate Payments"
    assert not doc.body.startswith("#")


def test_chunks_keep_citation_metadata():
    chunks = chunk_documents(load_documents(KB_DIR))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for doc_id in {c.document_id for c in chunks}:
        positions = [c.position for c in chunks if c.document_id == doc_id]
        assert positions == list(range(len(positions)))
    first = next(c for c in chunks if c.chunk_id == "billing-refunds#0")
    assert first.title == "Refunds And Duplicate Payments"
    assert "30 calendar days" in first.text
    assert first.embedding_text.startswith(first.title)


def test_paragraph_boundaries_and_reflow():
    doc = Document("d", "T", "line one\nline two\n\nsecond para", "d.md")
    assert [c.text for c in chunk_document(doc)] == ["line one line two", "second para"]


def test_long_paragraph_is_windowed_with_overlap():
    words = [f"w{i}" for i in range(25)]
    doc = Document("d", "T", " ".join(words), "d.md")
    chunks = chunk_document(doc, max_words=10, overlap_words=3)
    assert [c.word_count for c in chunks] == [10, 10, 10, 4]
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert chunks[-1].text.split()[-1] == "w24"


def test_invalid_overlap_rejected():
    doc = Document("d", "T", "text", "d.md")
    with pytest.raises(ValueError):
        chunk_document(doc, max_words=5, overlap_words=5)


def test_index_stores_payload_and_rebuild_replaces():
    chunks = chunk_documents(load_documents(KB_DIR))
    client = open_client(None)
    embedder = FakeEmbedder()
    assert build_index(client, chunks, embedder) == len(chunks)
    assert build_index(client, chunks[:3], embedder) == 3  # no stale points

    build_index(client, chunks, embedder)
    target = next(c for c in chunks if c.chunk_id == "billing-refunds#1")
    query = embedder.encode([target.embedding_text])[0]
    hit = client.query_points(COLLECTION_NAME, query=query.tolist(), limit=1).points[0]
    assert hit.payload == target.to_payload()
    assert set(hit.payload) >= {"chunk_id", "document_id", "title", "position", "text"}
