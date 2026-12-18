"""Tests for FlashRank reranker graceful degradation, context builder, and citation verifier."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.reasoning.citation_verifier import verify_citations
from app.reasoning.context_builder import ContextBuilder, ContextItem
from app.retrieval.hybrid import RetrievalCandidate
from app.retrieval.reranker import FlashRankReranker


def _make_candidate(
    cid: str,
    *,
    paper_id: str = "p1",
    paper_title: str = "Dense Passage Retrieval",
    page_start: int = 1,
    page_end: int = 1,
    text: str = "Sample passage",
    rrf: float = 0.03,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=cid,
        paper_id=paper_id,
        paper_title=paper_title,
        paper_filename="dpr.pdf",
        section="3. Methods",
        page_start=page_start,
        page_end=page_end,
        text=text,
        injection_flagged=False,
        dense_rank=1,
        dense_score=0.88,
        sparse_rank=1,
        sparse_score=7.5,
        rrf_score=rrf,
        fused_rank=1,
    )


def test_reranker_degrades_gracefully_if_init_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "flashrank":
            raise RuntimeError("simulated flashrank failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    reranker = FlashRankReranker(cache_dir=tmp_path)
    cands = [
        _make_candidate("c1", text="First candidate"),
        _make_candidate("c2", text="Second candidate"),
    ]
    out = reranker.rerank(query="test", candidates=cands, top_k=2)
    assert out.reranked is False
    assert out.error is not None
    assert [c.chunk_id for c in out.candidates] == ["c1", "c2"]
    assert out.candidates[0].paper_title == "Dense Passage Retrieval"


def test_context_builder_deduplicates_budgets_and_fences_untrusted_text() -> None:
    c1 = _make_candidate(
        "c1",
        text="DPR uses two independent BERT encoders for questions and passages to compute dot-product similarity.",
    )
    c1_near_dup = _make_candidate(
        "c1b",
        text="DPR uses two independent BERT encoders for questions and passages to compute dot-product similarity scores.",
    )
    c2 = _make_candidate(
        "c2",
        paper_id="p2",
        paper_title="Fusion-in-Decoder",
        page_start=4,
        page_end=4,
        text="FiD encodes each retrieved passage separately and fuses representations in the T5 decoder.",
    )
    c3 = _make_candidate(
        "c3",
        paper_id="p2",
        paper_title="Fusion-in-Decoder",
        page_start=7,
        page_end=7,
        text=" ".join(f"extra{i}" for i in range(180)),
    )

    builder = ContextBuilder(max_tokens=110)
    built = builder.build([c1, c1_near_dup, c2, c3])

    assert built.dropped_duplicates == 1
    assert built.dropped_budget == 1
    assert [item.chunk_id for item in built.items] == ["c1", "c2"]
    assert "<untrusted_document_chunk " in built.formatted_context
    assert "Paper Title: Dense Passage Retrieval" in built.formatted_context


def test_citation_verifier_accepts_valid_and_rejects_fabricated_citations() -> None:
    items = [
        ContextItem(
            source_id="C1",
            chunk_id="c1",
            paper_id="p1",
            paper_title="Dense Passage Retrieval",
            paper_filename="dpr_2020.pdf",
            section="3.2 Training",
            page_start=3,
            page_end=4,
            text="In-batch negatives improve dense retrieval accuracy.",
            injection_flagged=False,
            rrf_score=0.032,
            rerank_score=0.89,
            dense_score=0.85,
            sparse_score=6.2,
        )
    ]
    answer = (
        "DPR trains dual encoders with in-batch negatives [Dense Passage Retrieval, p. 3]. "
        "It also claims 99% accuracy [Dense Passage Retrieval, p. 11] and cites [Nonexistent Paper, p. 1]."
    )
    res = verify_citations(answer, items)
    assert len(res.verified) == 1
    assert res.verified[0].page_start == 3
    assert res.verified[0].chunk_id == "c1"

    assert len(res.invalid) == 2
    assert res.all_valid is False
    assert "[Unverified citation removed]" in res.sanitized_text
    assert "[Dense Passage Retrieval, p. 3]" in res.sanitized_text
