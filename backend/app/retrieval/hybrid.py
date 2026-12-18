"""Hybrid retrieval combining dense FAISS and sparse BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.retrieval.embedder import EmbedderProtocol
from app.retrieval.sparse_store import BM25SparseStore, BM25WorkspaceCache
from app.retrieval.vector_store import FaissVectorStore
from app.storage.repositories import ChunkRepository


@dataclass(slots=True)
class RetrievalCandidate:
    """Retrieved chunk enriched with provenance and dense/sparse/RRF/rerank scores."""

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
    rrf_score: float = 0.0
    fused_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    hop_number: int = 1
    hop_numbers: list[int] = field(default_factory=lambda: [1])
    subquery: str | None = None
    matched_subqueries: list[str] = field(default_factory=list)


@dataclass(slots=True)
class HybridSearchResult:
    """Result of hybrid RRF fusion before or after cross-encoder reranking."""

    candidates: list[RetrievalCandidate]
    dense_count: int
    sparse_count: int
    fused_count: int
    bm25_cache_hit: bool = False


def fuse_rrf(
    *,
    dense_hits: list,
    sparse_hits: list,
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Fuse dense and sparse rankings via Reciprocal Rank Fusion and deduplicate by chunk_id."""
    merged: dict[str, dict[str, Any]] = {}

    for hit in dense_hits:
        entry = merged.setdefault(
            hit.chunk_id,
            {
                "chunk_id": hit.chunk_id,
                "dense_rank": None,
                "dense_score": None,
                "sparse_rank": None,
                "sparse_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["dense_rank"] = hit.rank
        entry["dense_score"] = hit.score
        entry["rrf_score"] += 1.0 / (rrf_k + hit.rank)

    for hit in sparse_hits:
        entry = merged.setdefault(
            hit.chunk_id,
            {
                "chunk_id": hit.chunk_id,
                "dense_rank": None,
                "dense_score": None,
                "sparse_rank": None,
                "sparse_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["sparse_rank"] = hit.rank
        entry["sparse_score"] = hit.score
        entry["rrf_score"] += 1.0 / (rrf_k + hit.rank)

    ordered = sorted(
        merged.values(),
        key=lambda item: (
            item["rrf_score"],
            item["dense_score"] if item["dense_score"] is not None else -1.0,
            item["sparse_score"] if item["sparse_score"] is not None else -1.0,
        ),
        reverse=True,
    )
    for idx, item in enumerate(ordered[:top_n], start=1):
        item["fused_rank"] = idx
    return ordered[:top_n]


class HybridRetriever:
    """Executes dense FAISS + sparse BM25 retrieval and RRF fusion for a workspace."""

    def __init__(
        self,
        *,
        embedder: EmbedderProtocol,
        vector_store: FaissVectorStore,
        chunk_repo: ChunkRepository,
        bm25_cache: BM25WorkspaceCache | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunk_repo = chunk_repo
        self.bm25_cache = bm25_cache

    def search(
        self,
        *,
        workspace_id: str,
        query: str,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = 60,
        hybrid_candidates_k: int = 20,
        allowed_paper_ids: set[str] | None = None,
        mode: str = "hybrid",
    ) -> HybridSearchResult:
        """Run dense, sparse, or hybrid RRF retrieval and attach full provenance."""
        if mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        if self.bm25_cache is not None:
            sparse_store, chunk_map, cache_hit = self.bm25_cache.get_or_build(
                db=self.chunk_repo.db,
                workspace_id=workspace_id,
                chunks_loader=lambda: self.chunk_repo.list_by_workspace_with_papers(workspace_id),
            )
            workspace_chunks = list(chunk_map.values())
        else:
            workspace_chunks = self.chunk_repo.list_by_workspace_with_papers(workspace_id)
            sparse_store = BM25SparseStore(workspace_chunks)
            chunk_map = {c["id"]: c for c in workspace_chunks}
            cache_hit = False

        if not workspace_chunks:
            return HybridSearchResult(
                candidates=[],
                dense_count=0,
                sparse_count=0,
                fused_count=0,
                bm25_cache_hit=cache_hit,
            )

        allowed_chunk_ids = (
            {c["id"] for c in workspace_chunks if c["paper_id"] in allowed_paper_ids}
            if allowed_paper_ids is not None
            else None
        )

        # 1. Dense retrieval (FAISS)
        dense_hits = []
        if mode in {"dense", "hybrid"} and self.vector_store.exists():
            query_vec = self.embedder.embed_query(query)
            dense_hits = self.vector_store.search(
                query_vec,
                top_k=dense_top_k,
                allowed_chunk_ids=allowed_chunk_ids,
            )

        # 2. Sparse retrieval (BM25)
        sparse_hits = []
        if mode in {"sparse", "hybrid"}:
            sparse_hits = sparse_store.search(
                query,
                top_k=sparse_top_k,
                allowed_paper_ids=allowed_paper_ids,
            )

        # 3. Fusion / Ranking
        if mode == "dense":
            fused = [
                {
                    "chunk_id": h.chunk_id,
                    "dense_rank": h.rank,
                    "dense_score": h.score,
                    "sparse_rank": None,
                    "sparse_score": None,
                    "rrf_score": float(h.score),
                    "fused_rank": h.rank,
                }
                for h in dense_hits[:hybrid_candidates_k]
            ]
        elif mode == "sparse":
            fused = [
                {
                    "chunk_id": h.chunk_id,
                    "dense_rank": None,
                    "dense_score": None,
                    "sparse_rank": h.rank,
                    "sparse_score": h.score,
                    "rrf_score": float(h.score),
                    "fused_rank": h.rank,
                }
                for h in sparse_hits[:hybrid_candidates_k]
            ]
        else:
            fused = fuse_rrf(
                dense_hits=dense_hits,
                sparse_hits=sparse_hits,
                rrf_k=rrf_k,
                top_n=hybrid_candidates_k,
            )

        candidates: list[RetrievalCandidate] = []
        for item in fused:
            chunk = chunk_map.get(item["chunk_id"])
            if not chunk:
                continue
            candidates.append(
                RetrievalCandidate(
                    chunk_id=chunk["id"],
                    paper_id=chunk["paper_id"],
                    paper_title=chunk.get("paper_title") or chunk.get("paper_filename") or "Untitled Paper",
                    paper_filename=chunk.get("paper_filename") or "",
                    section=chunk["section"],
                    page_start=chunk["page_start"],
                    page_end=chunk["page_end"],
                    text=chunk["text"],
                    injection_flagged=bool(chunk.get("injection_flagged", False)),
                    dense_rank=item["dense_rank"],
                    dense_score=item["dense_score"],
                    sparse_rank=item["sparse_rank"],
                    sparse_score=item["sparse_score"],
                    rrf_score=round(float(item["rrf_score"]), 6),
                    fused_rank=item["fused_rank"],
                )
            )

        return HybridSearchResult(
            candidates=candidates,
            dense_count=len(dense_hits),
            sparse_count=len(sparse_hits),
            fused_count=len(candidates),
            bm25_cache_hit=cache_hit,
        )
