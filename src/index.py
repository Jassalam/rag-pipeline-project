"""Embed chunks and store them in a local Qdrant collection.

Qdrant runs in *local mode* (embedded, file-backed; no server or Docker).
It is a vector database rather than a bare index: each point keeps the full
chunk metadata as its payload, so search results can be cited without a
second lookup. The collection is dropped and recreated on every build, so
the index always mirrors the current source files and never holds stale
chunks.
"""

import hashlib
import json
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .config import COLLECTION_NAME
from .ingestion import Chunk


class Embedder(Protocol):
    name: str
    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """MiniLM sentence embeddings, L2-normalised, run on CPU."""

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name if revision is None else f"{model_name}@{revision}"
        self._model = SentenceTransformer(model_name, revision=revision, device="cpu")
        self.dimension = int(self._model.get_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


def open_client(index_path: Path | None) -> QdrantClient:
    """File-backed client for a path, in-memory client for ``None`` (tests)."""

    if index_path is None:
        return QdrantClient(":memory:")
    index_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(index_path))


def corpus_fingerprint(chunks: list[Chunk], embedder_name: str) -> str:
    """Hash of every chunk payload plus the model: changes if either changes."""

    payload = json.dumps(
        [embedder_name] + [c.to_payload() for c in chunks], sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def index_is_current(client: QdrantClient, fingerprint: str) -> bool:
    if not client.collection_exists(COLLECTION_NAME):
        return False
    metadata = client.get_collection(COLLECTION_NAME).config.metadata or {}
    return metadata.get("corpus_fingerprint") == fingerprint


def build_index(client: QdrantClient, chunks: list[Chunk], embedder: Embedder) -> int:
    """Recreate the collection from ``chunks``; return the number of points."""

    if not chunks:
        raise ValueError("No chunks to index")
    vectors = embedder.encode([c.embedding_text for c in chunks])
    if vectors.shape != (len(chunks), embedder.dimension):
        raise ValueError(f"Unexpected embedding shape {vectors.shape}")

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=embedder.dimension, distance=models.Distance.COSINE
        ),
        metadata={
            "embedding_model": embedder.name,
            "corpus_fingerprint": corpus_fingerprint(chunks, embedder.name),
        },
    )
    client.upsert(
        COLLECTION_NAME,
        points=[
            models.PointStruct(
                # Deterministic IDs: the same chunk always maps to the same point.
                id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                vector=vector.tolist(),
                payload=chunk.to_payload(),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )
    return client.count(COLLECTION_NAME, exact=True).count
