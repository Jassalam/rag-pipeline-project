"""Settings shared by ingestion, indexing, retrieval, and generation.

Variables are prefixed ``RAG_`` where the reference solution reads a
similarly named variable (``TOP_K``, ``MIN_SCORE``) from the same ``.env``,
so tuning one implementation never silently changes the other.
"""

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

# LLM_PROVIDER value -> (LangChain provider, API key variable, model variable,
# default model). Keys are read from the environment by each LangChain
# integration; this module only checks that one is present.
PROVIDERS = {
    "groq": ("groq", "GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-20b"),
    "mistral": ("mistralai", "MISTRAL_API_KEY", "MISTRAL_MODEL", "ministral-14b-latest"),
    "openrouter": (
        "openrouter",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "google/gemma-4-26b-a4b-it:free",
    ),
    "google": ("google_genai", "GOOGLE_API_KEY", "GOOGLE_MODEL", "gemma-4-26b-a4b-it"),
    "openai": ("openai", "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-6-luna"),
}

GENERATION_MODES = ("auto", "extractive", "llm")


@dataclass(frozen=True)
class Settings:
    knowledge_base_dir: Path
    index_path: Path
    embedding_model: str
    embedding_revision: str | None
    chunk_max_words: int = 120
    chunk_overlap_words: int = 20
    # Retrieval and abstention (selected on data/evaluation/calibration.json;
    # see README "Milestone 2").
    top_k: int = 3
    min_score: float = 0.47
    context_min_score: float = 0.35
    min_term_coverage: float = 0.5
    # Generation
    generation_mode: str = "auto"
    llm_provider: str = "groq"

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("RAG_TOP_K must be at least 1")
        for name in ("min_score", "context_min_score", "min_term_coverage"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.context_min_score > self.min_score:
            raise ValueError("context_min_score cannot exceed min_score")
        if self.generation_mode not in GENERATION_MODES:
            raise ValueError(f"RAG_GENERATION_MODE must be one of {GENERATION_MODES}")
        if self.llm_provider not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}")

    @property
    def llm_api_key_set(self) -> bool:
        return bool(os.getenv(PROVIDERS[self.llm_provider][1], "").strip())

    @property
    def llm_model(self) -> str:
        _, _, model_var, default = PROVIDERS[self.llm_provider]
        return os.getenv(model_var, "").strip() or default

    @property
    def use_llm(self) -> bool:
        if self.generation_mode == "auto":
            return self.llm_api_key_set
        return self.generation_mode == "llm"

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
            top_k=int(os.getenv("RAG_TOP_K", "3")),
            min_score=float(os.getenv("RAG_MIN_SCORE", "0.47")),
            context_min_score=float(os.getenv("RAG_CONTEXT_MIN_SCORE", "0.35")),
            min_term_coverage=float(os.getenv("RAG_MIN_TERM_COVERAGE", "0.5")),
            generation_mode=os.getenv("RAG_GENERATION_MODE", "auto").strip().lower(),
            llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower(),
        )
