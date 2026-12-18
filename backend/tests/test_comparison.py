"""Unit, integration, and integrity tests for Phase 4B Research Paper Comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.base import LLMQuotaError, LLMResult
from app.main import create_app
from app.reasoning.comparison_service import (
    COMPARISON_DIMENSIONS,
    PaperComparisonService,
    count_unsupported_claims,
)
from tests.conftest import build_pdf_bytes
from tests.test_multihop import FocusedTokenReranker
from tests.test_qa_and_llm import DeterministicStubEmbedder


class MockComparisonGeminiSuccess:
    """Mock Gemini returning grounded structured comparison JSON."""

    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def __init__(self, pid_a: str, pid_b: str, inject_cross_paper_error: bool = False) -> None:
        self.pid_a = pid_a
        self.pid_b = pid_b
        self.inject_cross_paper_error = inject_cross_paper_error

    def is_configured(self) -> bool:
        return True

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
    ) -> LLMResult:
        bad_cite = " [Second Method Paper, p. 1]" if self.inject_cross_paper_error else ""
        payload = {
            "methodology": {
                "paper_summaries": {
                    self.pid_a: f"DPR Study trains dual BERT encoders with in-batch negatives [DPR Study, p. 1].{bad_cite}",
                    self.pid_b: "Second Method Paper processes retrieved passages with a T5 decoder [Second Method Paper, p. 1].",
                },
                "comparative_analysis": (
                    "DPR Study relies on dual BERT encoders [DPR Study, p. 1], whereas "
                    "Second Method Paper uses a T5 decoder [Second Method Paper, p. 1]."
                ),
            },
            "metrics_results": {
                "paper_summaries": {
                    self.pid_a: "DPR Study achieves 78.4 percent recall [DPR Study, p. 2].",
                    self.pid_b: "Fabricated claim that should never overwrite deterministic Not reported.",
                },
                "comparative_analysis": "DPR Study reports 78.4 percent recall [DPR Study, p. 2], while Second Method Paper does not report metrics.",
            },
        }
        return LLMResult(text=json.dumps(payload), provider="gemini", model="gemini-2.5-flash")

    def stream_generate(self, **kwargs) -> Iterator[str]:
        yield "{}"


class MockComparisonGemini429:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return True

    def generate(self, **kwargs) -> LLMResult:
        raise LLMQuotaError("Gemini free-tier quota exceeded (HTTP 429).")

    def stream_generate(self, **kwargs) -> Iterator[str]:
        raise LLMQuotaError("Gemini free-tier quota exceeded (HTTP 429).")


def _ingest_comparison_papers(client: TestClient) -> tuple[str, str, str, str]:
    ws_id = client.post("/api/workspaces", json={"name": "Comparison Test WS"}).json()["id"]

    pdf_a = build_pdf_bytes(
        [
            [
                "1 Introduction",
                "DPR Study addresses the research problem and objective of open-domain passage retrieval.",
                "Our proposed methodology trains a dual-encoder BERT architecture with in-batch negatives.",
                "Each question encoder and passage encoder outputs dense 768-dimensional embeddings.",
            ],
            [
                "4 Experiments",
                "Datasets and experimental setup use Natural Questions and TriviaQA Wikipedia splits.",
                "Evaluation metrics and table results achieve 78.4% top-20 accuracy and 41.5 EM.",
                "Key findings show dense retrieval outperforms BM25; limitations include lexical entity misses.",
            ],
        ],
        title="DPR Study",
        author="Karpukhin",
    )
    # Paper B reports methodology/architecture/datasets/results/limitations clearly
    pdf_b = build_pdf_bytes(
        [
            [
                "1 Introduction",
                "Second Method Paper tackles the research problem of generative open-domain question answering.",
                "The proposed method processes passages independently in a T5 encoder-decoder architecture.",
                "Training optimizes cross-entropy loss using Adam optimizer on sequence-to-sequence generation.",
            ],
            [
                "4 Experiments",
                "Datasets and experimental setup evaluate Natural Questions, TriviaQA, and SQuAD benchmarks.",
                "Evaluation metrics report 48.2 and 51.4 exact match accuracy in Table 1.",
                "Key findings demonstrate linear scaling; assumptions and limitations include high training GPU hours.",
            ],
        ],
        title="Second Method Paper",
        author="Izacard",
    )
    # Paper C is minimal: only methodology, NO datasets/metrics/limitations, plus References
    pdf_c = build_pdf_bytes(
        [
            [
                "2 Method",
                "Third Sparse Note proposes an unsupervised query expansion method using heuristic term weights.",
                "The simple lexical pipeline adjusts term frequency weights without neural networks or benchmarks.",
            ],
            [
                "References",
                "Vladimir Karpukhin et al. 2020. Natural Questions evaluation metrics exact match 41.5% table results. "
                "Proceedings of the Association for Computational Linguistics (2020).",
            ],
        ],
        title="Third Sparse Note",
        author="Minimal Author",
    )

    ra = client.post(f"/api/workspaces/{ws_id}/documents", files={"file": ("dpr.pdf", pdf_a, "application/pdf")})
    rb = client.post(f"/api/workspaces/{ws_id}/documents", files={"file": ("fid.pdf", pdf_b, "application/pdf")})
    rc = client.post(f"/api/workspaces/{ws_id}/documents", files={"file": ("sparse.pdf", pdf_c, "application/pdf")})
    assert ra.status_code == 201 and rb.status_code == 201 and rc.status_code == 201

    idx = client.post(f"/api/workspaces/{ws_id}/index", json={"force_reindex": True})
    assert idx.status_code == 200
    assert idx.json()["vector_index_ready"] is True
    return ws_id, ra.json()["id"], rb.json()["id"], rc.json()["id"]


def test_two_paper_and_three_paper_comparison_evidence_only_and_persistence(tmp_path: Path) -> None:
    """Compare 2 and 3 papers across all 8 dimensions in Evidence-Only mode and retrieve persisted reports."""
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        gemini_api_key=None,
        min_rerank_score=0.05,
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), reranker=FocusedTokenReranker())
    with TestClient(app) as client:
        ws_id, pa, pb, pc = _ingest_comparison_papers(client)

        # Two-paper full 8-dimension comparison
        resp2 = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pb]},
        )
        assert resp2.status_code == 200
        body = resp2.json()
        assert body["mode"] == "evidence_only"
        assert body["citations_valid"] is True
        assert body["cross_paper_attribution_valid"] is True
        assert [d["dimension_key"] for d in body["dimensions"]] == [d.key for d in COMPARISON_DIMENSIONS]
        assert body["coverage_summary"]["supported_dimensions"] >= 7

        # Verify strict paper-scoped retrieval and page-level provenance
        for dim in body["dimensions"]:
            if dim["dimension_key"] == "similarities_differences":
                continue
            for finding in dim["paper_findings"]:
                assert finding["status"] == "supported"
                for ev in finding["evidence"]:
                    assert ev["paper_id"] == finding["paper_id"]
                    assert ev["page_start"] >= 1
                for cit in finding["verified_citations"]:
                    assert cit["paper_id"] == finding["paper_id"]

        # Retrieve persisted comparison via GET list and detail endpoints
        comp_id = body["comparison_id"]
        listed = client.get(f"/api/workspaces/{ws_id}/comparisons")
        assert listed.status_code == 200
        assert any(row["comparison_id"] == comp_id for row in listed.json())

        fetched = client.get(f"/api/workspaces/{ws_id}/comparisons/{comp_id}")
        assert fetched.status_code == 200
        assert fetched.json()["comparison_id"] == comp_id
        assert len(fetched.json()["dimensions"]) == 8

        # Three-paper comparison
        resp3 = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pb, pc], "dimensions": ["methodology", "metrics_results"]},
        )
        assert resp3.status_code == 200
        b3 = resp3.json()
        assert len(b3["papers"]) == 3
        assert b3["cross_paper_attribution_valid"] is True


def test_not_reported_and_bibliography_exclusion_and_cross_paper_isolation(tmp_path: Path) -> None:
    """Missing metrics/datasets return Not reported despite matching References text."""
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        min_rerank_score=0.05,
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), reranker=FocusedTokenReranker())
    with TestClient(app) as client:
        ws_id, pa, _pb, pc = _ingest_comparison_papers(client)

        resp = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={
                "paper_ids": [pa, pc],
                "dimensions": ["methodology", "datasets_setup", "metrics_results"],
                "force_evidence_only": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        dims = {d["dimension_key"]: d for d in body["dimensions"]}

        # Paper C has methodology, so methodology is supported for both papers
        assert dims["methodology"]["status"] == "supported"

        # Paper C only mentions metrics inside its References page -> must be excluded -> Not reported!
        metrics_findings = {f["paper_id"]: f for f in dims["metrics_results"]["paper_findings"]}
        assert metrics_findings[pa]["status"] == "supported"
        assert metrics_findings[pc]["status"] == "not_reported"
        assert metrics_findings[pc]["summary"].startswith("Not reported")
        assert metrics_findings[pc]["evidence"] == []
        assert dims["metrics_results"]["status"] == "partial"
        assert "Not reported" in dims["metrics_results"]["comparative_analysis"]
        assert body["cross_paper_attribution_valid"] is True


def test_gemini_structured_comparison_cross_paper_guard_and_429_fallback(tmp_path: Path) -> None:
    """Gemini mode grounds claims, blocks Not-Reported overwrites & cross-paper citations, and falls back on 429."""
    # First get paper IDs with offline app, then run with mock Gemini providers
    s_init = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        min_rerank_score=0.05,
    )
    init_app = create_app(s_init, embedder=DeterministicStubEmbedder(), reranker=FocusedTokenReranker())
    with TestClient(init_app) as client:
        ws_id, pa, pb, pc = _ingest_comparison_papers(client)

    # 1. Valid Gemini structured JSON (and verify deterministic NOT_REPORTED cannot be overwritten by LLM)
    app_ok = create_app(
        s_init,
        embedder=DeterministicStubEmbedder(),
        reranker=FocusedTokenReranker(),
        llm_provider=MockComparisonGeminiSuccess(pa, pc, inject_cross_paper_error=False),
    )
    with TestClient(app_ok) as client:
        r_ok = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pc], "dimensions": ["methodology", "metrics_results"]},
        )
        assert r_ok.status_code == 200
        bok = r_ok.json()
        assert bok["mode"] == "grounded_llm"
        assert bok["provider_used"] == "gemini"
        dims = {d["dimension_key"]: d for d in bok["dimensions"]}
        # Mock tried to invent metrics for Paper C, but deterministic Not reported must stay intact!
        mf = {f["paper_id"]: f for f in dims["metrics_results"]["paper_findings"]}
        assert mf[pc]["status"] == "not_reported"
        assert mf[pc]["summary"].startswith("Not reported")

    # 2. Cross-paper attribution violation inside Paper A's summary must be caught and stripped
    app_bad = create_app(
        s_init,
        embedder=DeterministicStubEmbedder(),
        reranker=FocusedTokenReranker(),
        llm_provider=MockComparisonGeminiSuccess(pa, pb, inject_cross_paper_error=True),
    )
    with TestClient(app_bad) as client:
        r_bad = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pb], "dimensions": ["methodology"]},
        )
        assert r_bad.status_code == 200
        bbad = r_bad.json()
        assert bbad["citations_valid"] is False
        assert bbad["cross_paper_attribution_valid"] is False
        meth_a = next(
            f for f in bbad["dimensions"][0]["paper_findings"] if f["paper_id"] == pa
        )
        assert "[Unverified citation removed]" in meth_a["summary"]

    # 3. HTTP 429 rate-limit fallback degrades cleanly to Evidence-Only
    app_429 = create_app(
        s_init,
        embedder=DeterministicStubEmbedder(),
        reranker=FocusedTokenReranker(),
        llm_provider=MockComparisonGemini429(),
    )
    with TestClient(app_429) as client:
        r_429 = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pb], "dimensions": ["methodology"]},
        )
        assert r_429.status_code == 200
        b429 = r_429.json()
        assert b429["mode"] == "evidence_only"
        assert "429" in (b429["fallback_reason"] or "")
        assert b429["citations_valid"] is True


def test_comparison_validation_errors_and_unsupported_claim_counter(tmp_path: Path) -> None:
    """Reject duplicate, malformed, and nonexistent paper IDs cleanly, and verify unsupported-claim counter."""
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), reranker=FocusedTokenReranker())
    with TestClient(app) as client:
        ws_id, pa, pb, _pc = _ingest_comparison_papers(client)

        # Duplicate paper IDs
        r_dup = client.post(f"/api/workspaces/{ws_id}/compare", json={"paper_ids": [pa, pa]})
        assert r_dup.status_code == 400

        # Malformed paper ID (path traversal)
        r_bad = client.post(f"/api/workspaces/{ws_id}/compare", json={"paper_ids": [pa, "../evil"]})
        assert r_bad.status_code == 400

        # Nonexistent paper ID
        r_missing = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, "00000000-0000-0000-0000-000000000000"]},
        )
        assert r_missing.status_code == 404

        # Unsupported dimension key
        r_dim = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pb], "dimensions": ["nonexistent_dimension"]},
        )
        assert r_dim.status_code == 400

    # Unsupported claim detector catches uncited declarative claims while ignoring cited/Not-reported text
    assert count_unsupported_claims(
        "DPR uses dual BERT encoders [DPR Study, p. 1]. It achieves 99% SOTA without citations.",
        [{"raw_citation": "[DPR Study, p. 1]"}],
    ) == 1
    assert count_unsupported_claims("Not reported.", [], is_not_reported=True) == 0


def test_evidence_only_deduplication_table_filtering_and_cited_but_unsupported_audit() -> None:
    """Verify table-noise filtering, duplicate/overlapping sentence suppression, and cited-but-unsupported detection."""
    from app.reasoning.citation_verifier import verify_citations
    from app.reasoning.comparison_service import (
        _DIMENSION_BY_KEY,
        _select_dimension_sentences,
        audit_claim_support,
    )
    from app.reasoning.context_builder import ContextBuilder, ContextItem
    from app.retrieval.hybrid import RetrievalCandidate

    # 1. Table axis noise ("[Extracted Tables]", rotated "1-eguor", numbers) is filtered out in favor of real prose;
    #    identical sentence repeated across section "5.1" and "A.1" is deduplicated.
    items = [
        ContextItem(
            source_id="C1",
            chunk_id="c1",
            paper_id="p1",
            paper_title="Prefix Study",
            paper_filename="prefix.pdf",
            section="5.1 Datasets and Metrics",
            page_start=5,
            page_end=5,
            text=(
                "5.1 Datasets and Metrics We evaluate on three standard generation datasets: E2E, WebNLG, and DART.\n"
                "[Extracted Tables]\n"
                "method FT PT 100 200 300 400 500 training_data_size 10 11 12 13 36 1-eguor | method FT PT |"
            ),
            injection_flagged=False,
            rrf_score=0.03,
            rerank_score=0.95,
            dense_score=0.8,
            sparse_score=2.0,
        ),
        ContextItem(
            source_id="C2",
            chunk_id="c2",
            paper_id="p1",
            paper_title="Prefix Study",
            paper_filename="prefix.pdf",
            section="A.1 Datasets and Metrics",
            page_start=13,
            page_end=13,
            text=(
                "A.1 Datasets and Metrics We evaluate on three standard generation datasets: E2E, WebNLG, and DART. "
                "For summarization we additionally evaluate on the XSUM abstractive news dataset."
            ),
            injection_flagged=False,
            rrf_score=0.025,
            rerank_score=0.85,
            dense_score=0.75,
            sparse_score=1.8,
        ),
    ]
    extracted = _select_dimension_sentences(items, _DIMENSION_BY_KEY["datasets_setup"], max_sentences=2)
    assert "[Extracted Tables]" not in extracted
    assert "1-eguor" not in extracted
    assert "E2E, WebNLG, and DART" in extracted
    assert "XSUM" in extracted
    # Repeated p.5 and p.13 copies of E2E/WebNLG/DART must appear only ONCE!
    assert extracted.lower().count("e2e, webnlg, and dart") == 1
    assert "[Prefix Study, p. 5]" in extracted
    assert "[Prefix Study, p. 13]" in extracted

    # 2. Overlapping chunks (>80% Jaccard) deduplicated cleanly by ContextBuilder
    cands = [
        RetrievalCandidate(
            chunk_id="ov1",
            paper_id="p1",
            paper_title="Prefix Study",
            paper_filename="prefix.pdf",
            section="3 Method",
            page_start=3,
            page_end=3,
            text="Prefix-tuning prepends trainable continuous vectors while keeping base transformer parameters fixed.",
            injection_flagged=False,
            rrf_score=0.03,
        ),
        RetrievalCandidate(
            chunk_id="ov2",
            paper_id="p1",
            paper_title="Prefix Study",
            paper_filename="prefix.pdf",
            section="3 Method",
            page_start=3,
            page_end=4,
            text="Prefix-tuning prepends trainable continuous vectors while keeping base transformer parameters frozen and fixed.",
            injection_flagged=False,
            rrf_score=0.028,
        ),
    ]
    built = ContextBuilder(max_tokens=1000).build(cands)
    assert len(built.items) == 1
    assert built.dropped_duplicates == 1

    # 3. Valid format + valid page citation that does NOT support its associated claim -> detected!
    bogus_claim = "Prefix Study trains quantum photonics circuits with 99.9% superconductor efficiency [Prefix Study, p. 5]."
    ver = verify_citations(bogus_claim, items)
    assert ver.all_valid is True  # format & page match!
    claim_audit = audit_claim_support(
        text=bogus_claim,
        verified_citations=ver.verified,
        context_items=items,
    )
    assert claim_audit["uncited_claim_count"] == 0
    assert claim_audit["cited_but_unsupported_count"] == 1
    assert claim_audit["cited_lexical_support_rate"] == 0.0

    # Genuinely supported sentence -> cited_but_unsupported_count == 0
    good_claim = "Prefix Study evaluates on E2E, WebNLG, and DART datasets [Prefix Study, p. 5]."
    ver_good = verify_citations(good_claim, items)
    good_audit = audit_claim_support(
        text=good_claim,
        verified_citations=ver_good.verified,
        context_items=items,
    )
    assert good_audit["cited_but_unsupported_count"] == 0
    assert good_audit["cited_lexical_support_rate"] == 1.0


def test_similarities_differences_requires_dual_evidence_and_excludes_missing_dims(tmp_path: Path) -> None:
    """Similarities/differences must require both papers and never frame missing dimensions as differences."""
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        min_rerank_score=0.05,
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), reranker=FocusedTokenReranker())
    with TestClient(app) as client:
        ws_id, pa, pb, pc = _ingest_comparison_papers(client)

        # Case 1: Comparing DPR (pa) vs minimal Paper C (pc) across datasets_setup (not_reported for C) & similarities_differences:
        # Zero prior dimensions supported by BOTH -> similarities_differences MUST be not_reported!
        r_no_shared = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={
                "paper_ids": [pa, pc],
                "dimensions": ["datasets_setup", "metrics_results", "similarities_differences"],
                "force_evidence_only": True,
            },
        )
        assert r_no_shared.status_code == 200
        b1 = r_no_shared.json()
        sim1 = next(d for d in b1["dimensions"] if d["dimension_key"] == "similarities_differences")
        assert sim1["status"] == "not_reported"
        assert "Not reported" in sim1["comparative_analysis"]
        assert "not treated as confirmed differences" in sim1["comparative_analysis"]

        # Case 2: Including methodology (supported for BOTH pa and pc) + metrics_results (partial):
        # similarities_differences uses ONLY methodology and explicitly excludes metrics_results
        r_partial = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={
                "paper_ids": [pa, pc],
                "dimensions": ["methodology", "metrics_results", "similarities_differences"],
                "force_evidence_only": True,
            },
        )
        assert r_partial.status_code == 200
        b2 = r_partial.json()
        sim2 = next(d for d in b2["dimensions"] if d["dimension_key"] == "similarities_differences")
        assert sim2["status"] == "partial"
        assert "Comparable dimension (Proposed Methodology)" in sim2["comparative_analysis"]
        assert "Evaluation Metrics and Reported Results (partial)" in sim2["comparative_analysis"]
        assert "not treated as confirmed differences" in sim2["comparative_analysis"]

        # Case 3: Three-paper comparison maintains strict per-paper attribution across every finding slot
        r_three = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={
                "paper_ids": [pa, pb, pc],
                "dimensions": ["methodology", "datasets_setup", "similarities_differences"],
                "force_evidence_only": True,
            },
        )
        assert r_three.status_code == 200
        b3 = r_three.json()
        assert b3["cross_paper_attribution_valid"] is True
        for dim in b3["dimensions"]:
            for f in dim["paper_findings"]:
                assert all(ev["paper_id"] == f["paper_id"] for ev in f["evidence"])
                assert all(c["paper_id"] == f["paper_id"] for c in f["verified_citations"])

    # Case 4: Gemini asserting a single-cited similarity claim triggers Comparative Integrity notice
    class UnbalancedSimGemini:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash"

        def is_configured(self) -> bool:
            return True

        def generate(self, **kwargs) -> LLMResult:
            payload = {
                "methodology": {
                    "paper_summaries": {
                        pa: "DPR Study uses dual BERT encoders [DPR Study, p. 1].",
                        pb: "Second Method Paper uses T5 decoder [Second Method Paper, p. 1].",
                    },
                    "comparative_analysis": "DPR uses BERT [DPR Study, p. 1] while FiD uses T5 [Second Method Paper, p. 1].",
                },
                "similarities_differences": {
                    "comparative_analysis": "Both models are completely equivalent in decoder architecture [DPR Study, p. 1]."
                },
            }
            return LLMResult(text=json.dumps(payload), provider="gemini", model="gemini-2.5-flash")

        def stream_generate(self, **kwargs) -> Iterator[str]:
            yield "{}"

    app_unbal = create_app(
        settings,
        embedder=DeterministicStubEmbedder(),
        reranker=FocusedTokenReranker(),
        llm_provider=UnbalancedSimGemini(),
    )
    with TestClient(app_unbal) as client:
        r_unbal = client.post(
            f"/api/workspaces/{ws_id}/compare",
            json={"paper_ids": [pa, pb], "dimensions": ["methodology", "similarities_differences"]},
        )
        assert r_unbal.status_code == 200
        bu = r_unbal.json()
        sim_u = next(d for d in bu["dimensions"] if d["dimension_key"] == "similarities_differences")
        assert "Comparative Integrity" in sim_u["comparative_analysis"]

