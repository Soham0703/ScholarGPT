"""FastAPI application factory and exception handlers for ScholarGPT."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.comparisons import router as comparisons_router
from app.api.contradictions import router as contradictions_router
from app.api.documents import router as documents_router
from app.api.eval import router as eval_router
from app.api.health import router as health_router
from app.api.knowledge_graph import router as knowledge_graph_router
from app.api.qa import router as qa_router
from app.api.retrieval import router as retrieval_router
from app.api.workspaces import router as workspaces_router
from app.config import Settings, get_settings
from app.exceptions import DuplicateDocumentError, ScholarGPTError
from app.llm.base import LLMProviderProtocol
from app.llm.gemini_provider import GeminiProvider
from app.logging_config import configure_logging
from app.retrieval.embedder import EmbedderProtocol, FastEmbedder
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.sparse_store import BM25WorkspaceCache
from app.storage.database import Database


logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    embedder: EmbedderProtocol | None = None,
    reranker: FlashRankReranker | None = None,
    llm_provider: LLMProviderProtocol | None = None,
) -> FastAPI:
    """Build and configure the ScholarGPT FastAPI application."""
    app_settings = settings or get_settings()
    configure_logging(app_settings)

    db = Database(app_settings.resolved_database_path())
    cache_dir = app_settings.resolved_model_cache_dir()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.init_db()
        app_settings.resolved_upload_dir().mkdir(parents=True, exist_ok=True)
        app_settings.resolved_index_dir().mkdir(parents=True, exist_ok=True)
        logger.info("ScholarGPT backend initialized (env=%s)", app_settings.app_env)
        yield

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.db = db
    application.state.bm25_cache = BM25WorkspaceCache()
    application.state.embedder = embedder or FastEmbedder(
        model_name=app_settings.fastembed_model,
        cache_dir=cache_dir / "fastembed",
    )
    application.state.reranker = reranker or FlashRankReranker(
        model_name=app_settings.flashrank_model,
        cache_dir=cache_dir / "flashrank",
    )
    application.state.llm_provider = llm_provider or GeminiProvider(
        api_key=app_settings.gemini_api_key,
        model_name=app_settings.gemini_model,
        timeout_seconds=app_settings.gemini_timeout_seconds,
    )

    @application.exception_handler(ScholarGPTError)
    async def handle_domain_error(_request: Request, exc: ScholarGPTError) -> JSONResponse:
        error_payload: dict[str, Any] = {
            "code": exc.error_code,
            "message": exc.message,
        }
        if isinstance(exc, DuplicateDocumentError):
            error_payload["existing_paper_id"] = exc.existing_paper_id
        return JSONResponse(status_code=exc.status_code, content={"error": error_payload})

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected internal error occurred.",
                }
            },
        )

    application.include_router(health_router)
    application.include_router(workspaces_router)
    application.include_router(documents_router)
    application.include_router(retrieval_router)
    application.include_router(qa_router)
    application.include_router(comparisons_router)
    application.include_router(knowledge_graph_router)
    application.include_router(contradictions_router)
    application.include_router(eval_router)

    return application


app = create_app()
