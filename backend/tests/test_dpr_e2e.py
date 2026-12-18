"""Real end-to-end Phase 2 test using the actual DPR PDF, FastEmbed, FAISS, BM25, RRF, and FlashRank."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app


DPR_PDF_PATH = PROJECT_ROOT / "phase0_benchmark" / "test_pdfs" / "dpr_2020.pdf"


@pytest.mark.skipif(not DPR_PDF_PATH.exists(), reason="DPR test PDF not present in phase0_benchmark/test_pdfs")
def test_end_to_end_dpr_pdf_hybrid_rag_pipeline(tmp_path: Path) -> None:
    """Verify full ingestion -> FastEmbed/FAISS -> BM25 -> RRF -> FlashRank -> Evidence-Only QA & Abstention."""
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "dpr_e2e.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        model_cache_dir=PROJECT_ROOT / "backend" / "data" / "models",
        max_upload_mb=20,
        max_pages_per_pdf=50,
        gemini_api_key=None,  # Force real Evidence-Only mode without external API dependency
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Create workspace and upload real 13-page DPR paper
        ws_id = client.post("/api/workspaces", json={"name": "DPR Real E2E"}).json()["id"]
        up = client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("dpr_2020.pdf", DPR_PDF_PATH.read_bytes(), "application/pdf")},
        )
        assert up.status_code == 201
        paper = up.json()
        assert paper["page_count"] == 13
        assert paper["chunk_count"] >= 40

        # 2. Index workspace with real FastEmbed (BAAI/bge-small-en-v1.5) -> FAISS
        idx_resp = client.post(f"/api/workspaces/{ws_id}/index", json={"force_reindex": False})
        assert idx_resp.status_code == 200
        idx_data = idx_resp.json()
        assert idx_data["vector_index_ready"] is True
        assert idx_data["total_vectors"] == paper["chunk_count"]
        assert idx_data["vector_dim"] == 384

        # 3. Hybrid retrieval + FlashRank reranking
        ret_resp = client.post(
            f"/api/workspaces/{ws_id}/retrieve",
            json={"query": "How does DPR use in-batch negatives during dual-encoder training?", "top_k": 5},
        )
        assert ret_resp.status_code == 200
        ret_data = ret_resp.json()
        assert ret_data["trace"]["dense_hits"] > 0
        assert ret_data["trace"]["sparse_hits"] > 0
        assert ret_data["trace"]["reranked"] is True
        assert len(ret_data["results"]) == 5
        top_hit = ret_data["results"][0]
        assert top_hit["rerank_score"] is not None
        assert top_hit["page_start"] >= 1

        # 4. Grounded QA (Evidence-Only mode)
        qa_resp = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "How does DPR train the passage and question encoders with in-batch negatives?"},
        )
        assert qa_resp.status_code == 200
        qa_data = qa_resp.json()
        assert qa_data["mode"] == "evidence_only"
        assert qa_data["citations_valid"] is True
        assert len(qa_data["verified_citations"]) >= 1
        assert "Direct Evidence" in qa_data["answer"]

        # 5. Out-of-scope query triggers abstention
        abstain_resp = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "What is the chemical formula of penicillin antibiotic synthesis?"},
        )
        assert abstain_resp.status_code == 200
        assert abstain_resp.json()["mode"] == "abstained"
