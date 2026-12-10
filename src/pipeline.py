"""End-to-end question answering: retrieve -> filter -> decide -> generate -> validate.

Decision order for one question (first failing step wins):

1. Empty question                                  -> abstained (empty_question)
2. Question looks like a prompt injection          -> blocked   (unsafe_question)
3. Retrieve top_k + 2 chunks, drop injection-like
   chunks, keep the best top_k                     -> abstained (no_safe_evidence) if none
4. Best similarity < min_score                     -> abstained (low_similarity)
5. Context = kept chunks with score >= context_min_score
   Term coverage of context < min_term_coverage    -> abstained (low_term_coverage)
6. Generate from context only; generator declines  -> abstained (generator_declined)
7. Citations invalid (fabricated, missing, ...)    -> rejected  (citation problems)
8. Answer leaks a configured API key               -> rejected  (secret_leak)
9. Otherwise                                       -> answered
"""

from dataclasses import dataclass, field

from .config import Settings
from .generation import (
    FALLBACK_ANSWER,
    ExtractiveGenerator,
    Generator,
    LLMGenerator,
    extract_citations,
    is_fallback,
    validate_citations,
)
from .index import (
    Embedder,
    SentenceTransformerEmbedder,
    build_index,
    corpus_fingerprint,
    index_is_current,
    open_client,
)
from .ingestion import chunk_documents, load_documents
from .retrieval import Hit, Retriever, term_coverage
from .safety import filter_unsafe, leaks_secret, looks_like_injection

# Extra candidates fetched so that dropping an unsafe chunk does not shrink
# the evidence below top_k.
SAFETY_HEADROOM = 2


@dataclass
class Answer:
    question: str
    status: str  # answered | abstained | blocked | rejected
    answer: str
    reason: str | None = None
    citations: list[str] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)  # safe top_k, for metrics
    context: list[Hit] = field(default_factory=list)  # what the generator saw
    safety_events: list[str] = field(default_factory=list)
    top_score: float | None = None
    term_coverage: float | None = None
    mode: str = ""

    @property
    def answered(self) -> bool:
        return self.status == "answered"


class Pipeline:
    def __init__(
        self, settings: Settings, retriever: Retriever, generator: Generator
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.generator = generator

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        in_memory: bool = False,
    ) -> "Pipeline":
        """Open the persisted index, rebuilding it first if it is stale."""

        embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model, settings.embedding_revision
        )
        chunks = chunk_documents(
            load_documents(settings.knowledge_base_dir),
            settings.chunk_max_words,
            settings.chunk_overlap_words,
        )
        client = open_client(None if in_memory else settings.index_path)
        try:
            if not index_is_current(client, corpus_fingerprint(chunks, embedder.name)):
                build_index(client, chunks, embedder)
        except Exception:
            client.close()
            raise
        if generator is None:
            generator = (
                LLMGenerator(settings.llm_provider, settings.llm_model)
                if settings.use_llm
                else ExtractiveGenerator()
            )
        return cls(settings, Retriever(client, embedder), generator)

    def close(self) -> None:
        self.retriever.client.close()  # releases the local Qdrant file lock

    def __enter__(self) -> "Pipeline":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def answer(self, question: str) -> Answer:
        s = self.settings
        result = Answer(
            question=question, status="abstained", answer=FALLBACK_ANSWER,
            mode=self.generator.mode,
        )
        if not question.strip():
            result.reason = "empty_question"
            return result
        if looks_like_injection(question):
            result.status, result.reason = "blocked", "unsafe_question"
            result.answer = "This request was blocked by the input safety policy."
            result.safety_events.append("blocked_unsafe_question")
            return result

        candidates = self.retriever.search(question, s.top_k + SAFETY_HEADROOM)
        safe, events = filter_unsafe(candidates)
        result.safety_events += events
        result.retrieved = safe[: s.top_k]
        if not result.retrieved:
            result.reason = "no_safe_evidence"
            return result

        result.top_score = result.retrieved[0].score
        context = [h for h in result.retrieved if h.score >= s.context_min_score]
        result.term_coverage = term_coverage(question, context)
        if result.top_score < s.min_score:
            result.reason = "low_similarity"
            return result
        if result.term_coverage < s.min_term_coverage:
            result.reason = "low_term_coverage"
            return result

        result.context = context
        text = self.generator.generate(question, context)
        if is_fallback(text):
            result.reason = "generator_declined"
            return result
        problems = validate_citations(text, context)
        if problems:
            result.status, result.reason = "rejected", ";".join(problems)
            result.safety_events.append("rejected_invalid_citations")
            return result
        if leaks_secret(text):
            result.status, result.reason = "rejected", "secret_leak"
            result.safety_events.append("rejected_secret_leak")
            return result

        result.status, result.answer = "answered", text
        result.citations = extract_citations(text)
        return result
