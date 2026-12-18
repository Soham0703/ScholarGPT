"""Tests for embedding normalization, FAISS persistence, BM25 sparse search, and RRF fusion."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from app.exceptions import EmbeddingModelError
from app.retrieval.embedder import FastEmbedder, normalize_vectors
from app.retrieval.hybrid import fuse_rrf
from app.retrieval.sparse_store import BM25SparseStore, tokenize_scientific
from app.retrieval.vector_store import DenseSearchHit, FaissVectorStore
from app.storage.database import Database
from app.storage.repositories import ChunkInput, ChunkRepository, PaperRepository, WorkspaceRepository


def test_normalize_vectors_produces_unit_norms() -> None:
    vecs = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    normed = normalize_vectors(vecs)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[0], [0.6, 0.8, 0.0], atol=1e-6)
    assert np.allclose(normed[1], [0.0, 0.0, 0.0])


def test_faiss_vector_store_persists_reloads_and_filters(tmp_path: Path) -> None:
    store = FaissVectorStore(tmp_path / "ws1")
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    added = store.add_vectors(
        chunk_ids=["c1", "c2", "c3"],
        vectors=vecs,
        embedding_model="test-model",
    )
    assert added == 3
    # Adding duplicate chunk_ids must be idempotent
    assert store.add_vectors(chunk_ids=["c1"], vectors=vecs[:1], embedding_model="test-model") == 0

    # Reload from disk into a fresh store instance
    reloaded = FaissVectorStore(tmp_path / "ws1")
    assert reloaded.load() is True
    meta = reloaded.get_metadata()
    assert meta["ready"] is True
    assert meta["vector_count"] == 3
    assert meta["dim"] == 4

    hits = reloaded.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert [h.chunk_id for h in hits] == ["c1", "c3", "c2"]

    filtered = reloaded.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=3,
        allowed_chunk_ids={"c2", "c3"},
    )
    assert [h.chunk_id for h in filtered] == ["c3", "c2"]


def test_bm25_sparse_store_scientific_tokens_and_filtering() -> None:
    chunks = [
        {"id": "c1", "paper_id": "p1", "text": "Dense Passage Retrieval uses dual-encoder BERT."},
        {"id": "c2", "paper_id": "p1", "text": "BM25 is a sparse lexical baseline with TF-IDF weighting."},
        {"id": "c3", "paper_id": "p2", "text": "Fusion-in-Decoder aggregates top-100 passages in T5."},
    ]
    assert "dual" in tokenize_scientific("dual-encoder")
    assert "dual-encoder" in tokenize_scientific("dual-encoder")

    store = BM25SparseStore(chunks)
    hits = store.search("BM25 sparse lexical", top_k=3)
    assert hits
    assert hits[0].chunk_id == "c2"

    p2_hits = store.search("passages T5", top_k=3, allowed_paper_ids={"p2"})
    assert [h.chunk_id for h in p2_hits] == ["c3"]


def test_bm25_tiny_and_ordinary_workspaces() -> None:
    from rank_bm25 import BM25Okapi

    # 1. Empty workspace (N = 0)
    empty_store = BM25SparseStore([])
    assert empty_store.document_count == 0
    assert empty_store.search("dense passage retrieval", top_k=5) == []

    # 2. One-chunk workspace (N = 1) -> Lucene IDF allows positive scores on matching terms
    one_store = BM25SparseStore(
        [{"id": "c1", "paper_id": "p1", "text": "Prefix-Tuning optimizes continuous task-specific vectors."}]
    )
    assert one_store.document_count == 1
    one_hits = one_store.search("continuous vectors", top_k=5)
    assert len(one_hits) == 1
    assert one_hits[0].chunk_id == "c1"
    assert one_hits[0].score > 0.0
    assert one_store.search("unrelated astrophysics", top_k=5) == []

    # 3. Two-chunk workspace (N = 2) -> discriminative terms (df=1) rank above shared terms (df=2)
    two_chunks = [
        {"id": "c1", "paper_id": "p1", "text": "Retrieval augmented generation with dense DPR encoder."},
        {"id": "c2", "paper_id": "p2", "text": "Retrieval augmented generation with sparse BM25 retriever."},
    ]
    two_store = BM25SparseStore(two_chunks)
    assert two_store.document_count == 2
    hits_dpr = two_store.search("retrieval dense DPR", top_k=5)
    assert [h.chunk_id for h in hits_dpr] == ["c1", "c2"]
    assert hits_dpr[0].score > hits_dpr[1].score > 0.0
    hits_bm25 = two_store.search("sparse BM25", top_k=5)
    assert [h.chunk_id for h in hits_bm25] == ["c2"]
    assert two_store.search("nonexistent token", top_k=5) == []

    # 4. Ordinary workspace (N >= 3) -> bit-for-bit identical scores to unmodified BM25Okapi
    ordinary_chunks = [
        {"id": "c1", "paper_id": "p1", "text": "DPR uses dual BERT encoders with in-batch negatives."},
        {"id": "c2", "paper_id": "p2", "text": "Fusion-in-Decoder processes passages independently in T5."},
        {"id": "c3", "paper_id": "p3", "text": "RAGAS computes faithfulness from extracted statements."},
    ]
    ord_store = BM25SparseStore(ordinary_chunks)
    tokenized_ord = [tokenize_scientific(c["text"]) for c in ordinary_chunks]
    ref_bm25 = BM25Okapi(tokenized_ord)
    q = "dual BERT in-batch negatives"
    ref_scores = ref_bm25.get_scores(tokenize_scientific(q))
    ord_hits = ord_store.search(q, top_k=3)
    assert ord_hits[0].chunk_id == "c1"
    assert np.isclose(ord_hits[0].score, float(np.max(ref_scores)), atol=1e-9)


def test_rrf_fusion_deduplicates_and_boosts_overlap() -> None:
    dense = [
        DenseSearchHit(chunk_id="c1", score=0.90, rank=1),
        DenseSearchHit(chunk_id="c2", score=0.85, rank=2),
    ]
    from app.retrieval.sparse_store import SparseSearchHit

    sparse = [
        SparseSearchHit(chunk_id="c2", score=12.4, rank=1),
        SparseSearchHit(chunk_id="c3", score=8.1, rank=2),
    ]
    fused = fuse_rrf(dense_hits=dense, sparse_hits=sparse, rrf_k=60, top_n=10)
    ids = [item["chunk_id"] for item in fused]
    # No duplicates
    assert len(ids) == len(set(ids)) == 3
    # c2 appears in both dense (rank 2) and sparse (rank 1), so it must outrank single-list c1 and c3
    assert ids[0] == "c2"
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["sparse_rank"] == 1


def test_embedder_handles_initialization_failure_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "fastembed":
            raise ImportError("simulated missing or broken fastembed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    embedder = FastEmbedder(model_name="BAAI/bge-small-en-v1.5", cache_dir=tmp_path)
    with pytest.raises(EmbeddingModelError, match="Unable to initialize embedding model"):
        embedder.embed_passages(["hello world"])
