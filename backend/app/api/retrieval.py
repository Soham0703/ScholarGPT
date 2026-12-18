"""Workspace indexing and hybrid retrieval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import (
    get_app_settings,
    get_hybrid_retriever,
    get_indexing_service,
    get_reranker,
    get_workspace_repo,
)
from app.config import Settings
from app.exceptions import IndexNotReadyError, NotFoundError
from app.retrieval.indexing_service import IndexingService
from app.retrieval.reranker import FlashRankReranker
from app.schemas.retrieval import (
    IndexWorkspaceRequest,
    RetrievalTraceSchema,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedChunkSchema,
    WorkspaceIndexStatusResponse,
)
from app.storage.repositories import ChunkRepository, WorkspaceRepository


router = APIRouter(prefix="/api/workspaces/{workspace_id}", tags=["retrieval"])


@router.post("/index", response_model=WorkspaceIndexStatusResponse)
def index_workspace(
    workspace_id: str,
    payload: IndexWorkspaceRequest | None = None,
    service: IndexingService = Depends(get_indexing_service),
) -> WorkspaceIndexStatusResponse:
    """Embed persisted workspace chunks and save FAISS index + chunk mappings."""
    force = payload.force_reindex if payload else False
    status_data = service.index_workspace(workspace_id, force_reindex=force)
    return WorkspaceIndexStatusResponse(**status_data)


@router.get("/index/status", response_model=WorkspaceIndexStatusResponse)
def get_index_status(
    workspace_id: str,
    service: IndexingService = Depends(get_indexing_service),
) -> WorkspaceIndexStatusResponse:
    """Return current FAISS and per-paper indexing status for a workspace."""
    return WorkspaceIndexStatusResponse(**service.get_status(workspace_id))


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_passages(
    workspace_id: str,
    payload: RetrieveRequest,
    request: Request,
    settings: Settings = Depends(get_app_settings),
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    service: IndexingService = Depends(get_indexing_service),
    reranker: FlashRankReranker = Depends(get_reranker),
) -> RetrieveResponse:
    """Execute hybrid retrieval (FAISS + BM25 + RRF) and optional FlashRank reranking."""
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")

    chunk_repo = ChunkRepository(service.workspace_repo.db)
    if not chunk_repo.list_by_workspace_with_papers(workspace_id):
        raise IndexNotReadyError("Workspace has no ingested chunks to retrieve from.")

    retriever = get_hybrid_retriever(request, workspace_id)
    hybrid_res = retriever.search(
        workspace_id=workspace_id,
        query=payload.query,
        dense_top_k=payload.dense_top_k or settings.dense_top_k,
        sparse_top_k=payload.sparse_top_k or settings.sparse_top_k,
        rrf_k=settings.rrf_k,
        hybrid_candidates_k=settings.hybrid_candidates_k,
        allowed_paper_ids=set(payload.paper_ids) if payload.paper_ids else None,
    )

    out_k = payload.top_k or settings.rerank_top_k
    if payload.use_reranker and hybrid_res.candidates:
        rr = reranker.rerank(query=payload.query, candidates=hybrid_res.candidates, top_k=out_k)
        final_candidates = rr.candidates
        reranked = rr.reranked
        rerank_error = rr.error
    else:
        final_candidates = hybrid_res.candidates[:out_k]
        reranked = False
        rerank_error = None

    return RetrieveResponse(
        workspace_id=workspace_id,
        query=payload.query,
        trace=RetrievalTraceSchema(
            dense_hits=hybrid_res.dense_count,
            sparse_hits=hybrid_res.sparse_count,
            fused_candidates=hybrid_res.fused_count,
            reranked=reranked,
            rerank_model=reranker.model_name if payload.use_reranker else None,
            rerank_error=rerank_error,
        ),
        results=[
            RetrievedChunkSchema(
                chunk_id=c.chunk_id,
                paper_id=c.paper_id,
                paper_title=c.paper_title,
                paper_filename=c.paper_filename,
                section=c.section,
                page_start=c.page_start,
                page_end=c.page_end,
                text=c.text,
                injection_flagged=c.injection_flagged,
                dense_rank=c.dense_rank,
                dense_score=c.dense_score,
                sparse_rank=c.sparse_rank,
                sparse_score=c.sparse_score,
                rrf_score=c.rrf_score,
                fused_rank=c.fused_rank,
                rerank_score=c.rerank_score,
                rerank_rank=c.rerank_rank,
            )
            for c in final_candidates
        ],
    )
