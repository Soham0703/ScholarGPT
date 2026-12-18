"""Pydantic schemas for workspace indexing, hybrid retrieval, and retrieval traces."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IndexWorkspaceRequest(BaseModel):
    """Payload to trigger workspace vector indexing."""

    force_reindex: bool = False


class IndexPaperStatusResponse(BaseModel):
    """Indexing status for a single ingested paper."""

    paper_id: str
    paper_title: str | None = None
    original_filename: str
    status: str
    indexed_chunk_count: int = 0
    embedding_model: str = ""
    vector_dim: int = 0
    error_message: str | None = None
    indexed_at: str | None = None


class WorkspaceIndexStatusResponse(BaseModel):
    """Aggregate indexing status for a workspace."""

    workspace_id: str
    vector_index_ready: bool
    total_vectors: int
    vector_dim: int
    embedding_model: str
    last_added_vectors: int = 0
    papers: list[IndexPaperStatusResponse] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    """Query payload for hybrid retrieval and optional reranking."""

    query: str = Field(min_length=1, max_length=1000)
    paper_ids: list[str] | None = None
    dense_top_k: int | None = Field(default=None, ge=1, le=100)
    sparse_top_k: int | None = Field(default=None, ge=1, le=100)
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_reranker: bool = True


class RetrievedChunkSchema(BaseModel):
    """Retrieved passage with full provenance and dense/sparse/RRF/rerank trace scores."""

    chunk_id: str
    paper_id: str
    paper_title: str
    paper_filename: str
    section: str
    page_start: int
    page_end: int
    text: str
    injection_flagged: bool
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    rrf_score: float
    fused_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None


class RetrievalTraceSchema(BaseModel):
    """Summary trace metadata for a hybrid retrieval call."""

    dense_hits: int
    sparse_hits: int
    fused_candidates: int
    reranked: bool
    rerank_model: str | None = None
    rerank_error: str | None = None


class RetrieveResponse(BaseModel):
    """Response payload for POST /api/workspaces/{workspace_id}/retrieve."""

    workspace_id: str
    query: str
    trace: RetrievalTraceSchema
    results: list[RetrievedChunkSchema] = Field(default_factory=list)
