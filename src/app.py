"""HTTP API and web UI for the Northstar support assistant.

Run locally:  uv run python -m src.cli serve
API docs:     http://127.0.0.1:8000/docs

The pipeline (embedding model + Qdrant index) is built once at startup.
Local Qdrant is not safe for concurrent use, so questions are answered one at
a time behind a lock; at ~20 ms per extractive answer this is not a
bottleneck for a single support team.
"""

import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .ingestion import load_documents
from .pipeline import Pipeline

STATIC_DIR = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 1000


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class EvidenceItem(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float
    used: bool  # passed to the generator


class Thresholds(BaseModel):
    min_score: float
    context_min_score: float
    min_term_coverage: float


class AskResponse(BaseModel):
    question: str
    status: str  # answered | abstained | blocked | rejected
    reason: str | None
    answer: str
    citations: list[str]
    top_score: float | None
    term_coverage: float | None
    safety_events: list[str]
    evidence: list[EvidenceItem]
    thresholds: Thresholds
    mode: str


class SourceItem(BaseModel):
    document_id: str
    title: str


class HealthResponse(BaseModel):
    status: str
    mode: str
    sources: list[SourceItem]
    thresholds: Thresholds


def _thresholds(settings: Settings) -> Thresholds:
    return Thresholds(
        min_score=settings.min_score,
        context_min_score=settings.context_min_score,
        min_term_coverage=settings.min_term_coverage,
    )


def create_app(
    pipeline_factory: Callable[[], Pipeline] | None = None,
) -> FastAPI:
    """Build the app; tests pass a factory that uses a fake embedder."""

    state: dict = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if pipeline_factory is not None:
            pipeline = pipeline_factory()
        else:
            settings = Settings.from_env()
            if settings.use_llm and not settings.llm_api_key_set:
                raise RuntimeError(
                    f"LLM mode needs an API key for LLM_PROVIDER={settings.llm_provider}"
                )
            pipeline = Pipeline.from_settings(settings)
        state["pipeline"] = pipeline
        state["sources"] = [
            SourceItem(document_id=d.document_id, title=d.title)
            for d in load_documents(pipeline.settings.knowledge_base_dir)
        ]
        try:
            yield
        finally:
            pipeline.close()

    app = FastAPI(
        title="Northstar Support Assistant",
        version="0.1.0",
        description=(
            "Answers support questions from approved Northstar articles with "
            "citations, or abstains. Prototype: see reports/evaluation_report.md."
        ),
        lifespan=lifespan,
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pipeline: Pipeline = state["pipeline"]
        return HealthResponse(
            status="ok",
            mode=pipeline.generator.mode,
            sources=state["sources"],
            thresholds=_thresholds(pipeline.settings),
        )

    @app.post("/api/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        pipeline: Pipeline = state["pipeline"]
        try:
            with lock:
                result = pipeline.answer(request.question)
        except Exception as exc:  # provider outage, timeout, bad key, ...
            raise HTTPException(
                status_code=502,
                detail=f"The answer service failed: {type(exc).__name__}. Try again, "
                "or switch RAG_GENERATION_MODE to extractive.",
            ) from exc
        used = {h.chunk.chunk_id for h in result.context}
        return AskResponse(
            question=result.question,
            status=result.status,
            reason=result.reason,
            answer=result.answer,
            citations=result.citations,
            top_score=result.top_score,
            term_coverage=result.term_coverage,
            safety_events=result.safety_events,
            evidence=[
                EvidenceItem(
                    chunk_id=h.chunk.chunk_id,
                    document_id=h.document_id,
                    title=h.chunk.title,
                    text=h.chunk.text,
                    score=h.score,
                    used=h.chunk.chunk_id in used,
                )
                for h in result.retrieved
            ],
            thresholds=_thresholds(pipeline.settings),
            mode=result.mode,
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
