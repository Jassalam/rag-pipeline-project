"""Settings shared by ingestion, indexing, and (later) retrieval."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Pinned so that the index is reproducible: a new upstream commit cannot
# silently change the vectors.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

COLLECTION_NAME = "northstar_kb"


@dataclass(frozen=True)
class Settings:
    knowledge_base_dir: Path
    index_path: Path
    embedding_model: str
    embedding_revision: str | None
    chunk_max_words: int
    chunk_overlap_words: int

    @classmethod
    def from_env(cls, root: Path = PROJECT_ROOT) -> "Settings":
        load_dotenv(root / ".env")
        model = os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        revision = os.getenv("EMBEDDING_REVISION") or (
            DEFAULT_EMBEDDING_REVISION if model == DEFAULT_EMBEDDING_MODEL else None
        )
        return cls(
            knowledge_base_dir=root / "data" / "knowledge_base",
            index_path=root / os.getenv("INDEX_PATH", "storage/qdrant"),
            embedding_model=model,
            embedding_revision=revision,
            chunk_max_words=int(os.getenv("CHUNK_MAX_WORDS", "120")),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "20")),
        )
