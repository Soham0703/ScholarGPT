"""Unit tests for Phase 3 retrieval metrics, grounding metrics, 4-way ablation, and determinism."""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.config import Settings
from app.eval.metrics import (
    compute_citation_evidence_support,
    compute_citation_validity_rate,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_retrieval_query,
)
from app.eval.runner import CONFIG_LABELS, run_benchmark
from app.reasoning.citation_verifier import CitationVerificationResult, InvalidCitation, VerifiedCitation
from app.reasoning.context_builder import ContextItem
from tests.conftest import build_pdf_bytes
from tests.test_qa_and_llm import DeterministicStubEmbedder, StubReranker


def test_retrieval_metrics_math_and_edge_cases() -> None:
    # Two distinct targets: hit t1 at rank 2, t2 at rank 4
    targets = [None, "t1", None, "t2", None]
    rel_flags = [False, True, False, True, False]

    assert compute_recall_at_k(targets, total_targets=2, k=5) == 1.0
    assert compute_recall_at_k(targets, total_targets=2, k=3) == 0.5
    assert compute_precision_at_k(rel_flags, k=5) == 0.4
    assert compute_mrr_at_k(rel_flags, k=10) == 0.5

    # Exact textbook NDCG@5: DCG = 1/log2(3) + 1/log2(5), IDCG = 1/log2(2) + 1/log2(3)
    gains = [0.0, 1.0, 0.0, 1.0, 0.0]
    ideal = [1.0, 1.0]
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(compute_ndcg_at_k(gains, ideal, k=5), expected_dcg / expected_idcg, rel_tol=1e-6)

    # Edge cases: no relevant targets or empty retrieved list
    assert compute_recall_at_k([], total_targets=0, k=5) == 0.0
    assert compute_mrr_at_k([], k=10) == 0.0
    assert compute_ndcg_at_k([], [], k=10) == 0.0
    assert evaluate_retrieval_query(retrieved_chunks=[], expected_evidence=[]) is None

    # Invariant: repeated chunks matching the same target must never make NDCG@10 exceed 1.0
    dup_res = evaluate_retrieval_query(
        retrieved_chunks=[
            {"paper_filename": "a.pdf", "page_start": 1, "page_end": 1, "text": "alpha beta"},
            {"paper_filename": "a.pdf", "page_start": 1, "page_end": 1, "text": "alpha beta extra"},
            {"paper_filename": "a.pdf", "page_start": 1, "page_end": 1, "text": "alpha beta third"},
        ],
        expected_evidence=[
            {
                "target_id": "t1",
                "paper_filename": "a.pdf",
                "target_pages": [1],
                "evidence_phrases": ["alpha beta"],
            }
        ],
    )
    assert dup_res is not None
    assert 0.0 <= dup_res.ndcg_at_10 <= 1.0
    assert dup_res.ndcg_at_10 == 1.0


def test_grounding_metrics_deterministic_behavior() -> None:
    ctx_item = ContextItem(
        source_id="C1",
        chunk_id="c1",
        paper_id="p1",
        paper_title="Dense Passage Retrieval",
        paper_filename="dpr.pdf",
        section="3.2 Training",
        page_start=3,
        page_end=4,
        text="In-batch negatives reuse gold passages in a mini-batch of size B to form B squared pairs.",
        injection_flagged=False,
        rrf_score=0.03,
        rerank_score=0.9,
        dense_score=0.8,
        sparse_score=10.0,
    )
    ver = CitationVerificationResult(
        verified=[
            VerifiedCitation(
                raw_citation="[Dense Passage Retrieval, p. 3]",
                paper_id="p1",
                paper_title="Dense Passage Retrieval",
                page_start=3,
                page_end=3,
                chunk_id="c1",
                section="3.2 Training",
            )
        ],
        invalid=[InvalidCitation(raw_citation="[Dense Passage Retrieval, p. 99]", reason="bad page")],
        sanitized_text="...",
    )
    assert compute_citation_validity_rate(mode="grounded_llm", verification=ver) == 0.5
    assert compute_citation_validity_rate(mode="abstained", verification=ver) is None

    answer = "In-batch negatives reuse gold passages in each mini-batch [Dense Passage Retrieval, p. 3]."
    support = compute_citation_evidence_support(
        answer_text=answer,
        verification=ver,
        context_items=[ctx_item],
    )
    assert support == 1.0


def test_four_way_ablation_and_repeat_consistency(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper_a.pdf").write_bytes(
        build_pdf_bytes(
            [
                ["Abstract", "AlphaRetriever uses dual BERT encoders with cosine similarity and in-batch negatives."],
                ["2. Results", "AlphaRetriever achieves 82.4 exact match on Natural Questions benchmark."],
            ],
            title="AlphaRetriever Study",
        )
    )
    dataset = {
        "dataset_name": "mini_test",
        "version": "1.0.0",
        "corpus_files": ["paper_a.pdf"],
        "questions": [
            {
                "id": "q1",
                "split": "test",
                "category": "single_hop",
                "query": "What exact match score does AlphaRetriever achieve on Natural Questions?",
                "expected_evidence": [
                    {
                        "target_id": "t1",
                        "paper_filename": "paper_a.pdf",
                        "target_pages": [2],
                        "evidence_phrases": ["82.4 exact match", "Natural Questions"],
                    }
                ],
            },
            {
                "id": "q2",
                "split": "test",
                "category": "unanswerable",
                "query": "What is the melting point of titanium nitride superconductors?",
                "expected_evidence": [],
            },
        ],
    }
    ds_path = tmp_path / "eval_dataset.json"
    ds_path.write_text(json.dumps(dataset), encoding="utf-8")

    run_reports = []
    for run_idx in range(2):
        s = Settings(
            app_env="test",
            database_path=tmp_path / f"db_{run_idx}.sqlite",
            upload_dir=tmp_path / f"up_{run_idx}",
            index_dir=tmp_path / f"idx_{run_idx}",
            min_avg_chars_per_page=10,
            min_rerank_score=0.20,
            gemini_api_key=None,
        )
        rep = run_benchmark(
            settings=s,
            dataset_path=ds_path,
            corpus_pdf_dir=pdf_dir,
            split="test",
            output_dir=tmp_path / f"out_{run_idx}",
            embedder=DeterministicStubEmbedder(),
            reranker=StubReranker(),
        )
        run_reports.append(rep)

    for cfg in CONFIG_LABELS:
        assert cfg in run_reports[0]["ablation"]
        # Repeated runs must produce identical deterministic retrieval metrics
        assert run_reports[0]["ablation"][cfg]["metrics"] == run_reports[1]["ablation"][cfg]["metrics"]

    assert run_reports[0]["grounding_and_safety"]["deterministic_metrics"]["refusal_accuracy"] == 1.0
    assert run_reports[0]["grounding_and_safety"]["model_judged_metrics"]["answer_faithfulness"] is None
    assert (tmp_path / "out_0" / "ablation_test.json").exists()
    assert (tmp_path / "out_0" / "ablation_test.csv").exists()
