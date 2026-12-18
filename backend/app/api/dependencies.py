"""Shared FastAPI dependency helpers."""

from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import LLMProviderProtocol
from app.llm.router import LLMRouter
from app.reasoning.comparison_service import PaperComparisonService
from app.reasoning.contradiction_service import ContradictionDiscoveryService
from app.reasoning.knowledge_graph import KnowledgeGraphService
from app.reasoning.qa_service import GroundedQAService
from app.reasoning.query_rewriter import QueryRewriter
from app.retrieval.embedder import EmbedderProtocol
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.indexing_service import IndexingService
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import FaissVectorStore
from app.storage.database import Database
from app.storage.repositories import (
    ChunkRepository,
    ComparisonRepository,
    ContradictionRepository,
    ConversationRepository,
    IndexStatusRepository,
    KnowledgeGraphRepository,
    PaperRepository,
    WorkspaceRepository,
)


def get_app_settings(request: Request) -> Settings:
    """Retrieve application settings attached to FastAPI app state."""
    return request.app.state.settings


def get_database(request: Request) -> Database:
    """Retrieve SQLite Database instance attached to FastAPI app state."""
    return request.app.state.db


def get_workspace_repo(request: Request) -> WorkspaceRepository:
    """Construct WorkspaceRepository for the current request."""
    return WorkspaceRepository(get_database(request))


def get_paper_repo(request: Request) -> PaperRepository:
    """Construct PaperRepository for the current request."""
    return PaperRepository(get_database(request))


def get_chunk_repo(request: Request) -> ChunkRepository:
    """Construct ChunkRepository for the current request."""
    return ChunkRepository(get_database(request))


def get_index_status_repo(request: Request) -> IndexStatusRepository:
    """Construct IndexStatusRepository for the current request."""
    return IndexStatusRepository(get_database(request))


def get_conversation_repo(request: Request) -> ConversationRepository:
    """Construct ConversationRepository for the current request."""
    return ConversationRepository(get_database(request))


def get_comparison_repo(request: Request) -> ComparisonRepository:
    """Construct ComparisonRepository for the current request."""
    return ComparisonRepository(get_database(request))


def get_embedder(request: Request) -> EmbedderProtocol:
    """Retrieve shared Embedder instance attached to app state."""
    return request.app.state.embedder


def get_reranker(request: Request) -> FlashRankReranker:
    """Retrieve shared FlashRankReranker instance attached to app state."""
    return request.app.state.reranker


def get_llm_provider(request: Request) -> LLMProviderProtocol | None:
    """Retrieve optional primary LLM provider attached to app state."""
    return request.app.state.llm_provider


def get_ingestion_pipeline(request: Request) -> IngestionPipeline:
    """Construct IngestionPipeline with app settings and repositories."""
    db = get_database(request)
    return IngestionPipeline(
        settings=get_app_settings(request),
        workspace_repo=WorkspaceRepository(db),
        paper_repo=PaperRepository(db),
        chunk_repo=ChunkRepository(db),
    )


def get_indexing_service(request: Request) -> IndexingService:
    """Construct IndexingService for workspace FAISS indexing."""
    db = get_database(request)
    return IndexingService(
        settings=get_app_settings(request),
        workspace_repo=WorkspaceRepository(db),
        chunk_repo=ChunkRepository(db),
        index_status_repo=IndexStatusRepository(db),
        embedder=get_embedder(request),
    )


def get_hybrid_retriever(request: Request, workspace_id: str) -> HybridRetriever:
    """Construct HybridRetriever bound to a workspace's FAISS store and SQLite chunks."""
    settings = get_app_settings(request)
    db = get_database(request)
    return HybridRetriever(
        embedder=get_embedder(request),
        vector_store=FaissVectorStore(settings.resolved_index_dir() / workspace_id),
        chunk_repo=ChunkRepository(db),
        bm25_cache=getattr(request.app.state, "bm25_cache", None),
    )


def get_qa_service(request: Request, workspace_id: str) -> GroundedQAService:
    """Construct GroundedQAService for a workspace."""
    db = get_database(request)
    provider = get_llm_provider(request)
    return GroundedQAService(
        settings=get_app_settings(request),
        workspace_repo=WorkspaceRepository(db),
        conversation_repo=ConversationRepository(db),
        hybrid_retriever=get_hybrid_retriever(request, workspace_id),
        reranker=get_reranker(request),
        llm_router=LLMRouter(provider),
        query_rewriter=QueryRewriter(provider),
    )


def get_comparison_service(request: Request, workspace_id: str) -> PaperComparisonService:
    """Construct PaperComparisonService for a workspace."""
    db = get_database(request)
    provider = get_llm_provider(request)
    return PaperComparisonService(
        settings=get_app_settings(request),
        workspace_repo=WorkspaceRepository(db),
        paper_repo=PaperRepository(db),
        chunk_repo=ChunkRepository(db),
        comparison_repo=ComparisonRepository(db),
        hybrid_retriever=get_hybrid_retriever(request, workspace_id),
        reranker=get_reranker(request),
        llm_router=LLMRouter(provider),
    )


def get_knowledge_graph_service(request: Request) -> KnowledgeGraphService:
    """Construct KnowledgeGraphService bound to SQLite repositories."""
    db = get_database(request)
    return KnowledgeGraphService(
        workspace_repo=WorkspaceRepository(db),
        paper_repo=PaperRepository(db),
        chunk_repo=ChunkRepository(db),
        kg_repo=KnowledgeGraphRepository(db),
        contradiction_repo=ContradictionRepository(db),
    )


def get_contradiction_service(request: Request, workspace_id: str) -> ContradictionDiscoveryService:
    """Construct ContradictionDiscoveryService bound to workspace retrieval and persistence."""
    db = get_database(request)
    provider = get_llm_provider(request)
    return ContradictionDiscoveryService(
        settings=get_app_settings(request),
        workspace_repo=WorkspaceRepository(db),
        paper_repo=PaperRepository(db),
        chunk_repo=ChunkRepository(db),
        contradiction_repo=ContradictionRepository(db),
        hybrid_retriever=get_hybrid_retriever(request, workspace_id),
        reranker=get_reranker(request),
        llm_router=LLMRouter(provider),
    )
